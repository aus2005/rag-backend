from enum import StrEnum


class ChunkingStrategy(StrEnum):
    FIXED = "fixed"
    SENTENCE = "sentence"