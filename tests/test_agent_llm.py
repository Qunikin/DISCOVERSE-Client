"""test_agent_llm.py — agent/llm.py 备用模型切换 (llm_bak) 单元测试。

不依赖真实网络: mock get_model / invoke, 验证:
  - 主模型连接失败 → 自动切备用
  - 主模型 JSON 解析失败 → 自动切备用
  - 无备用配置 (LLM_BAK=None) → 主模型失败直接抛错
  - 主备都失败 → 抛错
  - 主模型正常 → 不调用备用
"""
from __future__ import annotations

import unittest
from unittest import mock

from agent import llm

BAK = {"model": "bak", "base_url": "http://bak",
       "api_key": "k", "temperature": 0.0}
OK_JSON = '{"tasks": [{"template": "taskE", "params": {}}]}'


def make_model(text=OK_JSON, fail_times=0):
    """构造可注入的 fake 模型 (invoke 失败 fail_times 次后返回 text)。"""
    m = mock.MagicMock()
    state = {"fail": fail_times}

    def invoke(msgs):
        if state["fail"] > 0:
            state["fail"] -= 1
            raise RuntimeError("conn error")
        return mock.MagicMock(content=text)

    m.invoke.side_effect = invoke
    return m


class TestChatTextFallback(unittest.TestCase):
    def test_main_fails_then_bak_succeeds(self):
        """主模型连接失败 → 切备用模型成功。"""
        with mock.patch.object(llm.config, "LLM_BAK", BAK), \
                mock.patch.object(llm, "get_model", side_effect=[
                    make_model(fail_times=1), make_model()]):
            out = llm.chat_text("hi", retries=1)
        self.assertIn("taskE", out)

    def test_bak_absent_main_fails_raises(self):
        """无备用配置 → 主模型失败直接抛错。"""
        with mock.patch.object(llm.config, "LLM_BAK", None), \
                mock.patch.object(llm, "get_model", side_effect=[
                    make_model(fail_times=99)]):
            with self.assertRaises(RuntimeError):
                llm.chat_text("hi", retries=1)

    def test_both_fail_raises(self):
        """主备都失败 → 抛错。"""
        with mock.patch.object(llm.config, "LLM_BAK", BAK), \
                mock.patch.object(llm, "get_model", side_effect=[
                    make_model(fail_times=99), make_model(fail_times=99)]):
            with self.assertRaises(RuntimeError):
                llm.chat_text("hi", retries=1)

    def test_main_ok_bak_not_called(self):
        """主模型正常 → 不调用备用 (get_model 只调一次)。"""
        with mock.patch.object(llm.config, "LLM_BAK", BAK), \
                mock.patch.object(llm, "get_model", side_effect=[
                    make_model()]) as gm:
            out = llm.chat_text("hi", retries=0)
        self.assertIn("taskE", out)
        gm.assert_called_once_with(None)


class TestChatJsonFallback(unittest.TestCase):
    def test_main_unparseable_then_bak_succeeds(self):
        """主模型返回非 JSON → 切备用解析成功。"""
        with mock.patch.object(llm.config, "LLM_BAK", BAK), \
                mock.patch.object(llm, "get_model", side_effect=[
                    make_model(text="不是JSON!!"), make_model()]):
            out = llm.chat_json("task", retries=0)
        self.assertEqual(out["tasks"][0]["template"], "taskE")

    def test_main_conn_fail_then_bak_succeeds(self):
        """主模型连接失败 (chat_text 内切备) → 备用成功。"""
        with mock.patch.object(llm.config, "LLM_BAK", BAK), \
                mock.patch.object(llm, "get_model", side_effect=[
                    make_model(fail_times=99), make_model()]):
            out = llm.chat_json("task", retries=0)
        self.assertEqual(out["tasks"][0]["template"], "taskE")

    def test_bak_absent_parse_fail_raises(self):
        """无备用 + 主模型非 JSON → 抛错。"""
        with mock.patch.object(llm.config, "LLM_BAK", None), \
                mock.patch.object(llm, "get_model", side_effect=[
                    make_model(text="不是JSON!!")]):
            with self.assertRaises(RuntimeError):
                llm.chat_json("task", retries=0)


if __name__ == "__main__":
    unittest.main()
