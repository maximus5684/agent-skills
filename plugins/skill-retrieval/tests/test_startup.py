"""Cold import, hook isolation, and managed YAML compatibility."""
import builtins
import sys
from types import ModuleType

import bm25_retriever as br
from importlib import util
from pathlib import Path


def _load_plugin_module():
    spec = util.spec_from_file_location('probe', Path(__file__).parents[1] / '__init__.py')
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_hot_reload_does_not_reuse_a_bare_helper(monkeypatch):
    package = '_skill_reload_probe'
    spec = util.spec_from_file_location(package, Path(__file__).parents[1] / '__init__.py')
    module = util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, package, module)
    # The old plugin stored its helper under a name not evicted with the plugin.
    monkeypatch.setitem(sys.modules, 'bm25_retriever', br)
    try:
        spec.loader.exec_module(module)
        assert module.get_index is not br.get_index
        assert module.get_index.__module__ == package + '.scripts.bm25_retriever'
    finally:
        for name in tuple(sys.modules):
            if name.startswith(package + '.'):
                sys.modules.pop(name)


def test_context_local_suspension_does_not_touch_other_turns(monkeypatch):
    from contextvars import Context
    import pytest
    plugin = _load_plugin_module()
    lookups = []
    monkeypatch.setattr(plugin, 'get_index', lambda: lookups.append(True))
    def turn():
        return plugin._on_pre_llm_call('session', 'sample')
    with pytest.raises(RuntimeError):
        with plugin.without_skill_suggestions():
            assert turn() is None
            assert not lookups
            Context().run(turn)
            assert len(lookups) == 1
            raise RuntimeError('interrupted')
    turn()
    assert len(lookups) == 2


def test_existing_hermes_yaml_without_pyyaml(monkeypatch, tmp_path):
    import yaml
    monkeypatch.setitem(sys.modules, 'hermes_yaml', yaml)
    monkeypatch.setitem(sys.modules, 'yaml', None)
    skill = tmp_path / 'example' / 'SKILL.md'
    skill.parent.mkdir()
    skill.write_text('---\nname: example\ndescription: An example\n---\n')
    monkeypatch.setattr(br, 'SKILLS_ROOT', tmp_path)
    monkeypatch.setattr(br, 'CONFIG_PATH', tmp_path / 'config.yaml')
    monkeypatch.setattr(br, 'PLUGINS_ROOT', tmp_path / 'plugins')
    assert br.load_active_skills()[0]['name'] == 'example'
    br.CONFIG_PATH.write_text('skills: {disabled: [example]}')
    assert br.load_active_skills() == []


def test_registration_does_not_wait_on_the_importing_caller(monkeypatch):
    plugin = _load_plugin_module()
    agent = ModuleType('agent')
    agent.prompt_builder = ModuleType('agent.prompt_builder')
    agent.prompt_builder.build_skills_system_prompt = lambda: ''
    monkeypatch.setitem(sys.modules, 'agent', agent)
    caller = ModuleType('run_agent')
    monkeypatch.setitem(sys.modules, 'run_agent', caller)
    original = builtins.__import__
    def block(name, *args, **kwargs):
        assert name != 'run_agent', 'would wait for the parent import lock'
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', block)
    assert plugin._compact_skills_prompt()
    assert agent.prompt_builder.build_skills_system_prompt._skill_retrieval_patched
    assert not hasattr(caller, 'build_skills_system_prompt')
