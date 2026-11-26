"""Use one verified set of lecture figures in independently written chapters."""

from copy import deepcopy

from .illustrations import illustration_index
from .jobs import evidence_index
from .schemas import FIGURE_KINDS, coverage_blocks, replacement_blocks


class SharedFigures:
    def __init__(self, notes, evidence, replacements=None):
        self.figures, self.anchors, self.coverage = {}, {}, {}
        self.replacements = replacements or {}
        self.issues = notes["issues"]
        observations = illustration_index(evidence)
        self.pending = {}
        times = {s["id"]: s["start"] for s in evidence["segments"]}
        times.update({v["id"]: v["timestamp"] for v in evidence.get("visuals", [])})
        times.update({key: v["timestamp"] for key, v in observations.items()})
        start = evidence["media"].get("clip_start", 0)
        self.end = evidence["media"].get("clip_end", evidence["media"]["duration"])
        for chapter in notes["chapters"]:
            for item in chapter["illustration_coverage"]:
                identifier = item["illustration_id"]
                self.coverage[identifier] = item
                if item["exclusion_reason"] == "unresolved":
                    self.pending[identifier] = observations[identifier]["description"]
            for block in chapter["blocks"]:
                if block["kind"] in FIGURE_KINDS:
                    key = block["id"]
                    self.figures[key] = block
                    anchor = times.get(block["illustration_id"],
                                       min((times[i] for i in block["evidence_ids"] if i in times),
                                           default=chapter["start"]))
                    self.anchors[key] = max(start, min(anchor, self.end))

    def owned(self, chapter):
        return [key for key, t in self.anchors.items()
                if chapter["start"] <= t < chapter["end"] or t == chapter["end"] == self.end]

    def catalog(self, context):
        keys = set(self.owned(context["chapter"]))
        keys.update(key for i in context.get("required_illustration_ids", [])
                    for key in coverage_blocks(self.coverage[i]))
        catalog = []
        for key, block in self.figures.items():
            if key in keys or self.anchors[key] < context["chapter"]["start"]:
                entry = {k: block[k] for k in ("id", "kind", "caption", "content", "topic", "illustration_id",
                                               "illustration_crop_id", "generated_image_id")}
                catalog.append(dict(entry, in_chapter=key in keys))
        return catalog

    def prepare_context(self, context):
        context["shared_figures"] = self.catalog(context)
        context["pending_illustrations"] = {i: self.pending[i] for i in context.get("required_illustration_ids", [])
                                            if i in self.pending}
        context["required_illustration_ids"] = []
        for visual in context.get("visuals", []):
            visual.pop("illustrations", None)

    def apply(self, notes, contexts, evidence):
        from .notes import chapter_context

        result = deepcopy(notes)
        first_topics = {}
        local_evidence = {}
        imported_figures = [b for c in result["chapters"] for b in c["blocks"] if b["kind"] in FIGURE_KINDS]
        for chapter in result["chapters"]:
            context = contexts[chapter["id"]]
            sources = {b["id"]: b["illustration_id"] for b in context["shared_figures"]}
            sources.update({i: i for i in context.get("pending_illustrations", {})})
            # A source-less imported diagram may already cite the frame recovered by the primary edition.
            for figure in imported_figures:
                key, source = figure["id"], figure["illustration_id"]
                if source or sources.get(key) not in figure["evidence_ids"]:
                    sources[key] = source
            chapter["blocks"] = [b for b in chapter["blocks"] if b["kind"] not in FIGURE_KINDS]
            local = chapter_context(evidence, chapter)
            local_evidence[chapter["id"]] = evidence_index(local)
            required = local.get("required_illustration_ids", [])
            chapter["illustration_coverage"] = [self.coverage[i].copy() for i in required]
            for block in chapter["blocks"]:
                refs = []
                for ref in block["figure_refs"]:
                    # Reconciliation in a later chapter can replace a figure after drafting.
                    if ref not in sources:
                        raise ValueError(f"Unknown shared figure {ref} in {block['id']}")
                    if ref in self.figures and self.figures[ref]["illustration_id"] == sources[ref]:
                        targets = [ref]
                    elif sources[ref] in self.coverage:
                        targets = coverage_blocks(self.coverage[sources[ref]])
                    else:
                        targets = replacement_blocks(self.replacements.get(ref, []))
                    refs.extend(key for key in targets if key not in refs)
                for ref in refs:
                    first_topics.setdefault(ref, block["topic"] or chapter["title"])
                block["figure_refs"] = refs
        for chapter in result["chapters"]:
            # The editions can split a long chapter at different timestamps. Keep
            # the image itself and the source citations in this logical interval.
            remaining = {key: dict(self.figures[key], topic=first_topics.get(key, self.figures[key]["topic"]),
                                   evidence_ids=[i for i in self.figures[key]["evidence_ids"]
                                                 if i in local_evidence[chapter["id"]]])
                         for key in self.owned(chapter)}
            blocks = []
            for block in chapter["blocks"]:
                blocks.append(block)
                for ref in block["figure_refs"]:
                    if ref in remaining:
                        blocks.append(remaining.pop(ref))
            blocks.extend(remaining.values())
            chapter["blocks"] = blocks
        unresolved = {i for i, item in self.coverage.items() if item["exclusion_reason"] == "unresolved"}
        issues = {i["id"]: i for i in result["issues"]}
        issues.update({i["id"]: i for i in self.issues if i["id"].startswith("illustration_review_")
                       or unresolved.intersection(i["evidence_ids"])})
        result["issues"] = list(issues.values())
        return result
