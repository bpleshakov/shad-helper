"""The same validated note format is used by API and manual ChatGPT responses."""

import re
from itertools import pairwise
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, model_validator
from pydantic.json_schema import SkipJsonSchema

Identifier = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")]
FIGURE_KINDS = {"diagram", "screenshot", "illustration"}


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ReviewIssue(StrictModel):
    id: Identifier
    description: str
    evidence_ids: list[str] = Field(default_factory=list)
    status: Literal["open", "resolved"] = "open"
    resolution: str = ""

    @model_validator(mode="after")
    def resolved_explanation(self):
        if self.status == "resolved" and not self.resolution.strip():
            raise ValueError("A resolved review issue requires a resolution")
        return self


class UncertainFragment(StrictModel):
    text: str = Field(min_length=1)
    evidence_ids: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def single_paragraph(self):
        if not self.text.strip():
            raise ValueError("An uncertain fragment must contain non-whitespace text")
        if re.search(r"\n\s*\n", self.text):
            raise ValueError("An uncertain fragment cannot span multiple paragraphs")
        return self


class NoteBlock(StrictModel):
    id: Identifier
    kind: Literal[
        "text", "definition", "theorem", "proof", "math", "code", "diagram", "screenshot", "illustration", "clarification", "uncertain",
    ]
    content: str = Field(min_length=1)
    topic: str = ""
    evidence_ids: list[str] = Field(default_factory=list)
    caption: str = ""
    language: str = ""
    illustration_id: Identifier | Literal[""] = ""
    illustration_crop_id: str = Field(default="", pattern=r"^(?:[0-9a-f]{64})?$")
    generated_image_id: str = Field(default="", pattern=r"^(?:[0-9a-f]{64})?$")
    figure_refs: list[Identifier] = Field(default_factory=list)
    uncertain_fragments: list[UncertainFragment] = Field(default_factory=list)

    @model_validator(mode="after")
    def valid_uncertain_fragments(self, info: ValidationInfo):
        if len(self.figure_refs) != len(set(self.figure_refs)):
            raise ValueError("Figure references must be unique")
        if self.figure_refs and self.kind not in {
            "text", "definition", "theorem", "proof", "clarification", "uncertain",
        }:
            raise ValueError("Figure references are supported only in prose blocks")
        if self.illustration_crop_id and not self.illustration_id:
            raise ValueError("Refined crops require an illustration ID")
        if self.kind in {"screenshot", "illustration"} and not self.illustration_id:
            frames = (info.context or {}).get("cited_frames", ())
            if self.generated_image_id or not any(i in frames for i in self.evidence_ids):
                raise ValueError("Raster figures require an illustration ID")
        if self.generated_image_id and self.kind != "illustration":
            raise ValueError("Only generated illustrations may select a generated image")
        if self.illustration_id and self.kind not in FIGURE_KINDS:
            raise ValueError("Only illustration blocks may select a source crop")
        if not self.uncertain_fragments:
            return self
        if self.kind not in {"text", "definition", "theorem", "proof", "clarification", "uncertain"}:
            raise ValueError("Uncertain fragments are supported only in prose blocks")

        math_spans = []
        math_start = None
        for delimiter in re.finditer(r"\\[()]", self.content):
            if delimiter.group() == r"\(" and math_start is None:
                math_start = delimiter.start()
            elif delimiter.group() == r"\)" and math_start is not None:
                if re.search(r"\n\s*\n", self.content[math_start:delimiter.end()]):
                    raise ValueError("Inline math in a marked block cannot span multiple paragraphs")
                math_spans.append((math_start, delimiter.end()))
                math_start = None
            else:
                raise ValueError("Unbalanced inline math delimiters")
        if math_start is not None:
            raise ValueError("Unbalanced inline math delimiters")

        spans = []
        for fragment in self.uncertain_fragments:
            start = self.content.find(fragment.text)
            if start < 0 or self.content.find(fragment.text, start + 1) >= 0:
                raise ValueError("An uncertain fragment must match exactly once in block content")
            end = start + len(fragment.text)
            if not set(fragment.evidence_ids).issubset(self.evidence_ids):
                raise ValueError("Uncertain fragment evidence IDs must belong to the block")
            if any(left < start < right or left < end < right for left, right in math_spans):
                raise ValueError("An uncertain fragment must include the complete inline math expression")
            spans.append((start, end))
        spans.sort()
        if any(left[1] > right[0] for left, right in pairwise(spans)):
            raise ValueError("Uncertain fragments must not overlap")
        return self


class IllustrationCoverage(StrictModel):
    illustration_id: Identifier
    block_id: Identifier | Literal[""] = ""
    # Only the publication verifier can establish coverage by several finished figures.
    additional_block_ids: SkipJsonSchema[list[Identifier]] = Field(
        default_factory=list, exclude_if=lambda ids: not ids)
    exclusion_reason: Literal[
        "", "decoration", "lecturer_or_clothing", "code_or_interface",
        "text_or_formulas", "no_instructional_visual", "unresolved",
    ] = ""

    @model_validator(mode="after")
    def represented_or_excluded(self):
        if bool(self.block_id) == bool(self.exclusion_reason):
            raise ValueError("Illustration coverage requires either a block or an exclusion reason")
        if self.additional_block_ids and (not self.block_id or self.block_id in self.additional_block_ids
                or len(self.additional_block_ids) != len(set(self.additional_block_ids))):
            raise ValueError("Joint illustration coverage requires distinct figure blocks")
        return self


def coverage_blocks(item: dict) -> list[str]:
    return [item["block_id"], *item.get("additional_block_ids", [])] if item["block_id"] else []


def replacement_blocks(value: str | list[str]) -> list[str]:
    """Older decisions and single-figure replacements store just the ID."""
    return [value] if isinstance(value, str) else value


class Chapter(StrictModel):
    id: Identifier
    title: str = Field(min_length=1)
    start: float = Field(ge=0)
    end: float = Field(gt=0)
    blocks: list[NoteBlock]
    illustration_coverage: list[IllustrationCoverage] = Field(default_factory=list)

    @model_validator(mode="after")
    def valid_interval(self):
        if self.end <= self.start:
            raise ValueError("Chapter end must be after its start")
        return self


class GlossaryTerm(StrictModel):
    term: str
    definition: str


class LectureNotes(StrictModel):
    title: str = Field(min_length=1)
    language: Literal["ru"] = "ru"
    chapters: list[Chapter] = Field(min_length=1)
    glossary: list[GlossaryTerm] = Field(default_factory=list)
    issues: list[ReviewIssue] = Field(default_factory=list)

    @model_validator(mode="after")
    def stable_identifiers(self):
        identifiers = [chapter.id for chapter in self.chapters]
        identifiers += [block.id for chapter in self.chapters for block in chapter.blocks]
        identifiers += [issue.id for issue in self.issues]
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("Note, chapter, and issue IDs must be unique")
        return self


class OutlineChapter(StrictModel):
    id: Identifier
    title: str
    start: float = Field(ge=0)
    end: float = Field(gt=0)


class LectureOutline(StrictModel):
    title: str
    chapters: list[OutlineChapter] = Field(min_length=1)
    glossary: list[GlossaryTerm] = Field(default_factory=list)
