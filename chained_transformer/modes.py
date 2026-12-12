from __future__ import annotations

from dataclasses import dataclass

TURN_OPEN = "<|im_start|>"
TURN_CLOSE = "<|im_end|>"
ASSISTANT = TURN_OPEN + "assistant\n"
THINK_CLOSE = "</think>"
TOOL_OPEN = "<tool_call>"
TOOL_CLOSE = "</tool_call>"


@dataclass
class ModeTracker:
    assistant: bool = False
    thinking_done: bool = False
    fence: str = ""
    tool: bool = False
    line: str = ""
    recent: str = ""

    @property
    def writer(self) -> bool:
        return self.thinking_done and not self.fence and not self.tool

    def feed(self, piece: str) -> bool:
        for char in piece:
            self.recent = (self.recent + char)[-len(ASSISTANT) :]
            if self.recent.endswith((TURN_OPEN, TURN_CLOSE)):
                self.assistant = self.thinking_done = self.tool = False
                self.line = self.fence = ""
            elif self.recent.endswith(ASSISTANT):
                self.assistant = True
            elif self.assistant:
                self._read(char)
        return self.writer

    def _read(self, char: str) -> None:
        if not self.thinking_done:
            self.thinking_done = self.recent.endswith(THINK_CLOSE)
        elif self.tool:
            self.tool = not self.recent.endswith(TOOL_CLOSE)
        elif not self.fence and self.recent.endswith(TOOL_OPEN):
            self.tool = True
            self.line = ""
        elif char != "\n":
            self.line += char
        else:
            line = self.line.strip()
            self.line = ""
            if self.fence:
                if line.startswith(self.fence) and not line.strip(self.fence[0]):
                    self.fence = ""
            elif line.startswith(("```", "~~~")):
                info = line.lstrip(line[0])
                if line[0] == "~" or "`" not in info:
                    self.fence = line[: len(line) - len(info)]


def protected_blocks(answer: str) -> list[str]:
    tracker = ModeTracker()
    tracker.feed(ASSISTANT + THINK_CLOSE)
    blocks = []
    start = 0
    for i, char in enumerate(answer):
        was_writer = tracker.writer
        if tracker.feed(char) == was_writer:
            continue
        if was_writer:
            start = i + 1 - len(TOOL_OPEN) if tracker.tool else answer.rfind("\n", 0, i) + 1
        else:
            blocks.append(answer[start : i + 1].rstrip("\n"))
    ended_in_block = not tracker.writer
    if not tracker.feed("\n"):
        raise ValueError("unclosed code fence or tool call")
    if ended_in_block:
        blocks.append(answer[start:])
    return blocks
