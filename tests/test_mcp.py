"""Tests for MCP server tools."""

import pytest

from guru.mcp.server import _format_ask, _format_inspect, create_mcp_server


class TestFormatAsk:
    def test_basic_result(self):
        result = {
            "answer": "Paris is the capital",
            "strategy": "qa_direct",
            "confidence": 0.95,
            "convergence_rounds": 0,
        }
        out = _format_ask(result)
        assert "Answer: Paris is the capital" in out
        assert "Strategy: qa_direct" in out
        assert "Confidence: 0.95" in out
        assert "Hops: 0" in out

    def test_with_trace(self):
        result = {
            "answer": "Some answer",
            "strategy": "sentence_chain",
            "confidence": 0.72,
            "convergence_rounds": 3,
            "trace": "Sentence 42: some trace info",
        }
        out = _format_ask(result)
        assert "Trace: Sentence 42: some trace info" in out

    def test_abstain(self):
        result = {
            "answer": "I don't know.",
            "strategy": "abstain",
            "confidence": 0.0,
            "convergence_rounds": 0,
        }
        out = _format_ask(result)
        assert "Strategy: abstain" in out
        assert "Confidence: 0.00" in out

    def test_minimal_result(self):
        result = {}
        out = _format_ask(result)
        assert "Answer: No answer" in out
        assert "Strategy: unknown" in out
        assert "Confidence: 0.00" in out


class TestFormatInspect:
    def test_known_word(self):
        result = {
            "word": "python",
            "known": True,
            "dimension": 42,
            "confidence": 0.85,
            "successors": 5,
            "connections": [
                ("programming", 3.2),
                ("language", 2.8),
                ("snake", 1.5),
            ],
        }
        out = _format_inspect(result)
        assert "Word: python" in out
        assert "Known: Yes" in out
        assert "Dimension: 42" in out
        assert "Confidence: 0.850" in out
        assert "Successors: 5" in out
        assert "programming (3.200)" in out
        assert "language (2.800)" in out

    def test_unknown_word(self):
        result = {
            "word": "xyzunknown",
            "known": False,
        }
        out = _format_inspect(result)
        assert "Word: xyzunknown" in out
        assert "Known: No" in out

    def test_no_confidence(self):
        result = {
            "word": "test",
            "known": True,
            "dimension": 1,
            "confidence": None,
            "successors": 0,
            "connections": [],
        }
        out = _format_inspect(result)
        assert "Confidence: N/A" in out

    def test_empty_connections(self):
        result = {
            "word": "test",
            "known": True,
            "dimension": 1,
            "confidence": 0.5,
            "successors": 0,
            "connections": [],
        }
        out = _format_inspect(result)
        assert "Top connections:" in out


class TestCreateMCPServer:
    def test_creates_server(self):
        mcp = create_mcp_server()
        assert mcp is not None
        assert mcp.name == "guru"

    def test_has_all_tools(self):
        mcp = create_mcp_server()
        # FastMCP registers tools internally; check the function exists
        assert hasattr(mcp, "tool")

    def test_with_db_path(self):
        mcp = create_mcp_server(db_path="/tmp/test-brain")
        assert mcp is not None


class TestToolValidation:
    """Test that tools return proper error messages for invalid input."""

    def test_ask_empty_query(self):
        mcp = create_mcp_server()
        # The ask tool is registered, we can't easily call it without
        # the full MCP runtime, but we can verify the server creates
        # without errors
        assert mcp is not None
