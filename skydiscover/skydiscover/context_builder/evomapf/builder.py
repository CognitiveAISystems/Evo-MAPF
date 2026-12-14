"""Insight-aware context builder for EvoMAPF solution generation."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Union

from skydiscover.context_builder.default import DefaultContextBuilder
from skydiscover.context_builder.utils import prog_attr
from skydiscover.search.base_database import Program


class EvoMAPFContextBuilder(DefaultContextBuilder):
    """Default solution prompt plus compact agent insight summaries."""

    MAX_PROGRAM_INSIGHTS = 5
    MAX_LINEAGE_INSIGHTS = 5
    MAX_STAGE_SUMMARY_ITEMS = 6
    MAX_INSIGHT_CHARS = 320

    def build_prompt(
        self,
        current_program: Union[Program, Dict[str, Program]],
        context: Dict[str, Any] = None,
        **kwargs: Any,
    ) -> Dict[str, str]:
        context = context or {}
        prompt = super().build_prompt(current_program=current_program, context=context, **kwargs)
        insight_section = self._format_insight_context(
            current_program=current_program,
            other_context_programs=context.get("other_context_programs", {}),
        )
        if insight_section:
            prompt["user"] = self._insert_insight_section(prompt["user"], insight_section)
        return prompt

    def _insert_insight_section(self, user_message: str, insight_section: str) -> str:
        marker = "\n# Current Solution"
        if marker in user_message:
            return user_message.replace(marker, f"\n\n{insight_section}{marker}", 1)

        task_marker = "\n# Task"
        if task_marker in user_message:
            return user_message.replace(task_marker, f"\n\n{insight_section}{task_marker}", 1)

        return f"{user_message.rstrip()}\n\n{insight_section}\n"

    def _format_insight_context(
        self,
        current_program: Union[Program, Dict[str, Program]],
        other_context_programs: Union[List[Program], Dict[str, List[Program]]],
    ) -> str:
        programs = self._flatten_programs(current_program)
        programs.extend(self._flatten_programs(other_context_programs))

        program_lines: List[str] = []
        lineage_lines: List[str] = []
        stage_lines: List[str] = []
        seen_program = set()
        seen_lineage = set()
        seen_stage = set()

        for program in programs:
            for line in self._stage_summary_lines(program):
                if len(stage_lines) >= self.MAX_STAGE_SUMMARY_ITEMS:
                    break
                if line and line not in seen_stage:
                    seen_stage.add(line)
                    stage_lines.append(line)

            for item in self._agent_insights(program, "llm_insights"):
                if len(program_lines) >= self.MAX_PROGRAM_INSIGHTS:
                    break
                text = self._format_program_insight(item)
                if text and text not in seen_program:
                    seen_program.add(text)
                    program_lines.append(text)

            for item in self._agent_insights(program, "lineage_insights"):
                if len(lineage_lines) >= self.MAX_LINEAGE_INSIGHTS:
                    break
                text = self._format_lineage_insight(item)
                if text and text not in seen_lineage:
                    seen_lineage.add(text)
                    lineage_lines.append(text)

            if (
                len(program_lines) >= self.MAX_PROGRAM_INSIGHTS
                and len(lineage_lines) >= self.MAX_LINEAGE_INSIGHTS
                and len(stage_lines) >= self.MAX_STAGE_SUMMARY_ITEMS
            ):
                break

        if not program_lines and not lineage_lines and not stage_lines:
            return ""

        lines = ["# Evolution Insights", "Use these compact lessons as guidance, not as hard constraints."]
        if stage_lines:
            lines.append("\n## Stage-Aware Advisory Summary")
            lines.extend(stage_lines)
        if program_lines:
            lines.append("\n## Program Insights")
            lines.extend(program_lines)
        if lineage_lines:
            lines.append("\n## Parent -> Child Transition Lessons")
            lines.extend(lineage_lines)
        return "\n".join(lines) + "\n"

    def _flatten_programs(self, value: Any) -> List[Program]:
        if not value:
            return []
        if isinstance(value, Program):
            return [value]
        if isinstance(value, dict):
            programs: List[Program] = []
            for item in value.values():
                programs.extend(self._flatten_programs(item))
            return programs
        if isinstance(value, list):
            programs = []
            for item in value:
                programs.extend(self._flatten_programs(item))
            return programs
        return []

    def _agent_insights(self, program: Program, output_key: str) -> Iterable[Dict[str, Any]]:
        metadata = prog_attr(program, "metadata", {}) or {}
        agent_outputs = metadata.get("agent_outputs", {}) if isinstance(metadata, dict) else {}
        output = agent_outputs.get(output_key, {}) if isinstance(agent_outputs, dict) else {}
        insights = output.get("insights", []) if isinstance(output, dict) else []
        return [item for item in insights if isinstance(item, dict)]

    def _stage_summary_lines(self, program: Program) -> List[str]:
        metadata = prog_attr(program, "metadata", {}) or {}
        agent_outputs = metadata.get("agent_outputs", {}) if isinstance(metadata, dict) else {}
        summary = agent_outputs.get("stage_summary", {}) if isinstance(agent_outputs, dict) else {}
        if not isinstance(summary, dict):
            return []

        lines: List[str] = []
        for item in summary.get("recommendations", []):
            if not isinstance(item, dict):
                continue
            stage = str(item.get("stage") or item.get("agent_output_key") or "stage")
            recommend = item.get("recommend_proceed")
            confidence = item.get("confidence")
            rationale = self._truncate(str(item.get("rationale", "")).strip())
            if not rationale:
                continue
            if recommend is True:
                decision = "proceed"
            elif recommend is False:
                decision = "do not proceed"
            else:
                decision = "uncertain"
            confidence_text = f", confidence={confidence}" if confidence is not None else ""
            lines.append(f"- [{stage}] advisory={decision}{confidence_text}: {rationale}")

        seen_lines = set(lines)
        for text in summary.get("highlights", []):
            if isinstance(text, str) and text.strip():
                line = f"- {self._truncate(text.strip())}"
                if line not in seen_lines:
                    seen_lines.add(line)
                    lines.append(line)
        return lines

    def _format_program_insight(self, item: Dict[str, Any]) -> str:
        severity = str(item.get("severity", "medium"))
        tag = str(item.get("tag", "neutral"))
        gate = item.get("gate")
        insight = self._truncate(str(item.get("insight", "")).strip())
        if not insight:
            return ""
        prefix = f"- [{severity}/{tag}]"
        if gate:
            prefix += f" ({gate})"
        return f"{prefix} {insight}"

    def _format_lineage_insight(self, item: Dict[str, Any]) -> str:
        strategy = str(item.get("strategy", "refinement"))
        severity = str(item.get("severity", "medium"))
        gate = item.get("gate")
        description = self._truncate(str(item.get("description", "")).strip())
        if not description:
            return ""
        prefix = f"- [{severity}/{strategy}]"
        if gate:
            prefix += f" ({gate})"
        return f"{prefix} {description}"

    def _truncate(self, text: str) -> str:
        if len(text) <= self.MAX_INSIGHT_CHARS:
            return text
        return text[: self.MAX_INSIGHT_CHARS - 16].rstrip() + " ... [truncated]"
