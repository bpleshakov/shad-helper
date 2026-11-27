import json
from collections import Counter
from io import BytesIO

import pytest
from PIL import Image, ImageDraw

from shad_helper import crop_validation, illustration_crops, notes, rendering
from shad_helper.illustration_crops import resolve_crop
from shad_helper.illustration_generation import DRAWING_CHECK, resolve_generated_image
from shad_helper.illustrations import materialize_illustrations
from shad_helper.jobs import read_json, write_json
from shad_helper.schemas import LectureNotes


def video_job(job, *, with_candidate=False):
    evidence = {"schema_version": 5, "title": "Lecture", "media": {"duration": 30, "sha256": "a" * 64},
                "segments": [], "visuals": []}
    (job / "frames").mkdir()
    for identifier, time in (("board", 10), ("other", 20)):
        frame = Image.new("RGB", (120, 80), "white")
        if identifier == "board":
            ImageDraw.Draw(frame).line([(12, 60), (40, 40), (65, 40), (95, 15)], fill="black", width=2)
        frame.save(job / "frames" / f"{identifier}_{'a' * 12}.png")
        evidence["visuals"].append({"id": identifier, "timestamp": time, "status": "complete",
                                    "kind": "whiteboard", "text": "Мягкий порог", "formulas": [],
                                    "diagrams": [], "unreadable": [], "illustrations": []})
    if with_candidate:
        source = {"source_kind": "printed", "box": [0.1, 0.1, 0.9, 0.9], "description": "Формула"}
        crops = materialize_illustrations(job, [{"id": "other", "image": job / "frames/other_aaaaaaaaaaaa.png",
                                                "content": {"illustrations": [source]}}])
        evidence["visuals"][-1]["illustrations"] = crops["other"]
    write_json(job / "evidence.json", evidence)
    return evidence


class DrawingClient:
    model = "test"
    source_kind = "printed"

    def __init__(self, citations=("board",)):
        self.citations = citations
        self.calls = Counter()

    def complete(self, instructions, text, schema=None, *, images=()):
        data = json.loads(text)
        if schema == illustration_crops.CROP_SCHEMA:
            self.calls["locate"] += 1
            assert [label for label, _ in images] == ["FULL_FRAME", "CANDIDATE"]
            return {"status": "cropped", "box": [8, 10, 100, 66], "reason": "Границы графика"}
        if schema == crop_validation.SOURCE_KIND_SCHEMA:
            self.calls["verify"] += 1
            assert [label for label, _ in images] == ["FULL_FRAME", "MARKED_FRAME", "CROP"]
            attachments = dict(images)
            with Image.open(attachments["FULL_FRAME"]) as source, Image.open(attachments["CROP"]) as crop:
                assert crop.tobytes() == source.crop(data["box"]).tobytes()
                match = crop.convert("L").getextrema()[0] == 0
            checks = dict.fromkeys(("identity", "completeness", "readability", "cleanliness"), "pass")
            checks["identity"] = "pass" if match else "fail"
            return {"verdict": checks["identity"], "checks": checks, "defects": [] if match else ["wrong_figure"],
                    "repair": "none", "reason": "Проверен график", "source_kind": self.source_kind}
        chapter = data["chapter"]
        shared = "shared_figures" in data
        self.calls["logical" if shared else "primary"] += 1
        blocks = [{"id": "explanation", "kind": "text", "content": "Мягкий порог.",
                   "evidence_ids": ["board"], "figure_refs": ["graph"]}]
        if shared:
            assert [item["id"] for item in data["shared_figures"]] == ["graph"]
            assert [label for label, _ in images] == ["FIGURE graph"]
        else:
            blocks.append({"id": "graph", "kind": "diagram", "caption": "Мягкий порог",
                           "content": r"\draw (0,0)--(1,0);", "evidence_ids": list(self.citations)})
        coverage = [{"illustration_id": identifier, "exclusion_reason": "text_or_formulas"}
                    for identifier in data.get("required_illustration_ids", [])]
        return {"title": "Lecture", "chapters": [{**chapter, "blocks": blocks, "illustration_coverage": coverage}]}


@pytest.mark.parametrize("with_candidate", [False, True])
def test_cited_graph_uses_one_verified_crop_in_both_editions_and_on_resume(tmp_path, monkeypatch, with_candidate):
    monkeypatch.setattr(notes, "retry_delay", lambda *_: None)
    evidence = video_job(tmp_path, with_candidate=with_candidate)
    client = DrawingClient(("other", "board"))
    for _ in range(2):
        result = notes.generate_notes(tmp_path, tmp_path / "state", client=client)
        assert result.name == "main.tex"
        for workspace in (tmp_path, tmp_path / "logical"):
            prose, graph = read_json(workspace / "notes.json")["chapters"][0]["blocks"]
            assert prose["figure_refs"] == ["graph"]
            assert graph["kind"] == "screenshot" and graph["illustration_id"] == "board"
            crop = resolve_crop(tmp_path, evidence, "board", graph["illustration_crop_id"])
            with Image.open(crop) as pixels:
                assert pixels.size == (92, 56)
            with pytest.raises(ValueError, match="does not match its source"):
                resolve_crop(tmp_path, evidence, "other", graph["illustration_crop_id"])
        assert client.calls == {"primary": 1, "locate": 2, "verify": 2, "logical": 1}
        assert read_json(tmp_path / "evidence.json") == evidence


def test_failed_pixel_check_cannot_publish_or_cache_a_native_drawing(tmp_path, monkeypatch):
    evidence = video_job(tmp_path)
    client = DrawingClient(("other",))
    monkeypatch.setattr(notes, "retry_delay", lambda *_: None)
    result = notes.generate_notes(tmp_path, tmp_path / "state", client=client, order="chronological")
    assert result.name == "handoff"
    assert client.calls["verify"] == 1
    assert not (tmp_path / "notes.json").exists()
    with pytest.raises(ValueError):
        resolve_crop(tmp_path, evidence, "other")
    last = tmp_path / "handoff/requests/ch001/attempt-04"
    assert "other:" in json.loads(read_json(last / "call.json")["text"])["cited_drawing_feedback"]
    assert "graph" in read_json(last / "status.json")["error"]


def test_retry_can_cite_another_view_after_the_verifier_rejects_the_first(tmp_path, monkeypatch):
    class RevisedCitation(DrawingClient):
        def complete(self, instructions, text, schema=None, *, images=()):
            if feedback := json.loads(text).get("cited_drawing_feedback"):
                assert "graph" in feedback and "other:" in feedback
                self.citations = ("board",)
            return super().complete(instructions, text, schema, images=images)

    video_job(tmp_path, with_candidate=True)
    monkeypatch.setattr(notes, "retry_delay", lambda *_: None)
    client = RevisedCitation(("other",))
    assert notes.generate_notes(tmp_path, tmp_path / "state", client=client).name == "main.tex"
    result = read_json(tmp_path / "notes.json")["chapters"][0]
    assert result["blocks"][-1]["illustration_id"] == "board"
    assert client.calls == {"primary": 2, "locate": 2, "verify": 2, "logical": 1}


@pytest.mark.parametrize("legacy", [False, True], ids=["damaged-crop", "legacy-draft"])
def test_resume_repairs_the_saved_draft_without_requesting_new_notes(tmp_path, legacy):
    evidence = video_job(tmp_path)
    client = DrawingClient()

    def run():
        return notes.generate_notes(tmp_path, tmp_path / "state", client=client, order="chronological")

    assert run().name == "main.tex"
    path = tmp_path / "checkpoints/notes/ch001.json"
    saved = read_json(path)
    graph = saved["result"]["chapters"][0]["blocks"][-1]
    crop = resolve_crop(tmp_path, evidence, "board", graph["illustration_crop_id"])
    if legacy:
        response = read_json(tmp_path / "handoff/requests/ch001/attempt-01/response.json")
        graph.update(response["chapters"][0]["blocks"][-1], illustration_id="", illustration_crop_id="")
        write_json(path, saved)
    crop.write_bytes(b"damaged")
    assert run().name == "main.tex"
    assert run().name == "main.tex"
    checks = 1 if legacy else 2
    assert client.calls == {"primary": 1, "locate": checks, "verify": checks}
    graph = read_json(path)["result"]["chapters"][0]["blocks"][-1]
    assert resolve_crop(tmp_path, evidence, graph["illustration_id"], graph["illustration_crop_id"]).is_file()


def test_single_edition_recovers_before_sharing_a_legacy_sourceless_drawing(tmp_path):
    evidence = video_job(tmp_path)
    client = DrawingClient()
    assert notes.generate_notes(tmp_path, tmp_path / "state", client=client, order="chronological").name == "main.tex"
    saved = read_json(tmp_path / "notes.json")
    raw = read_json(tmp_path / "handoff/requests/ch001/attempt-01/response.json")
    saved["chapters"][0]["blocks"][-1] = raw["chapters"][0]["blocks"][-1]
    write_json(tmp_path / "notes.json", saved)
    assert notes.generate_notes(tmp_path, tmp_path / "state", client=client, order="logical").name == "main.tex"
    graph = read_json(tmp_path / "logical/notes.json")["chapters"][0]["blocks"][-1]
    assert resolve_crop(tmp_path, evidence, graph["illustration_id"], graph["illustration_crop_id"]).is_file()
    assert client.calls == {"primary": 2, "locate": 1, "verify": 1}


def test_imported_draft_keeps_its_prose_reference_in_both_editions(tmp_path):
    evidence = video_job(tmp_path)
    client = DrawingClient()
    outline = notes.default_outline(evidence)
    context = notes.chapter_context(evidence, outline["chapters"][0])
    reply = client.complete("", notes._chapter_prompt(context, outline, []))
    imported = tmp_path / "replies"
    write_json(imported / "ch001.json", reply)
    assert notes.generate_notes(tmp_path, tmp_path / "state", imported=imported, client=client).name == "main.tex"
    for workspace in (tmp_path, tmp_path / "logical"):
        prose, graph = read_json(workspace / "notes.json")["chapters"][0]["blocks"]
        assert prose["figure_refs"] == [graph["id"]] == ["graph"]
        assert graph["illustration_id"] == "board"
    assert client.calls["verify"] == 1


def test_verified_hand_drawing_is_redrawn_or_uses_its_verified_source(tmp_path):
    class GeneratedDrawing(DrawingClient):
        def generate_image(self, instructions, text, *, images):
            self.calls["generate"] += 1
            assert images[0][0].startswith("PRIMARY board")
            return images[0][1].read_bytes()

        def complete(self, instructions, text, schema=None, *, images=()):
            if instructions == DRAWING_CHECK:
                self.calls["check_generated"] += 1
                return {"verdict": "pass", "reason": "Сохранены ветви графика"}
            return super().complete(instructions, text, schema, images=images)

    for name, client in (("generated", GeneratedDrawing()), ("fallback", DrawingClient())):
        job = tmp_path / name
        job.mkdir()
        evidence = video_job(job)
        client.source_kind = "drawn"
        assert notes.generate_notes(job, job / "state", client=client).name == "main.tex"
        for workspace in (job, job / "logical"):
            graph = read_json(workspace / "notes.json")["chapters"][0]["blocks"][-1]
            assert graph["illustration_id"] == "board"
            if name == "generated":
                assert graph["kind"] == "illustration"
                assert resolve_generated_image(job, evidence, graph).is_file()
                assert client.calls["generate"] == client.calls["check_generated"] == 1
            else:
                assert graph["kind"] == "screenshot"
                assert resolve_crop(job, evidence, "board", graph["illustration_crop_id"]).is_file()
        assert client.calls["verify"] == 1


def test_later_reconciliation_preserves_shared_prose_reference_to_a_recovered_graph(tmp_path):
    evidence = video_job(tmp_path)
    assert notes.generate_notes(tmp_path, tmp_path / "state", client=DrawingClient()).name == "main.tex"
    canonical = read_json(tmp_path / "notes.json")
    logical = read_json(tmp_path / "logical/notes.json")
    contexts = {"ch001": read_json(tmp_path / "logical/handoff/inputs/ch001/context.json")}
    canonical["chapters"][0]["blocks"][-1]["id"] = "complete_graph"
    canonical["chapters"][0]["blocks"][0]["figure_refs"] = ["complete_graph"]
    shared = notes.SharedFigures(canonical, evidence, {"graph": "complete_graph"})
    result = shared.apply(logical, contexts, evidence)
    prose, figure = result["chapters"][0]["blocks"]
    assert prose["figure_refs"] == [figure["id"]] == ["complete_graph"]


class BoardMarginClient(DrawingClient):
    source_kind = "drawn"

    def __init__(self, kind="illustration"):
        super().__init__()
        self.kind = kind
        self.crop_purposes = []

    def complete(self, instructions, text, schema=None, *, images=()):
        if instructions.startswith(DRAWING_CHECK):
            self.calls["check_generated"] += 1
            assert "source_marks_to_omit" in instructions
            with Image.open(images[0][1]) as source, Image.open(dict(images)["GENERATED"]) as result:
                assert source.getpixel((2, 2)) != result.getpixel((2, 2))
                assert result.convert("L").getextrema()[0] == 0
            return {"verdict": "pass", "reason": "Рисунок сохраняет график"}
        response = super().complete(instructions, text, schema, images=images)
        if schema == illustration_crops.CROP_SCHEMA:
            self.crop_purposes.append(json.loads(text)["purpose"])
        elif schema == crop_validation.SOURCE_KIND_SCHEMA:
            assert json.loads(text)["purpose"] == "screenshot"
            response["checks"]["cleanliness"] = "fail"
            response.update(verdict="fail", defects=["unrelated_content"], repair="none",
                            reason="В углу обрывок соседней формулы")
        elif "shared_figures" not in json.loads(text):
            block = response["chapters"][0]["blocks"][-1]
            block["kind"] = self.kind
            if self.kind != "diagram":
                block["content"] = "Нулевой участок между порогами и две наклонные ветви."
        return response


@pytest.mark.parametrize("kind", ["diagram", "illustration", "screenshot"])
def test_visible_graph_with_board_text_can_be_redrawn_from_a_cited_frame(tmp_path, monkeypatch, kind):
    class WithRedraw(BoardMarginClient):
        def generate_image(self, instructions, text, *, images):
            self.calls["generate"] += 1
            assert images[0][0].startswith("PRIMARY board")
            assert "обрывок" in json.loads(text)["source_marks_to_omit"]
            if kind == "illustration":
                assert "наклонные ветви" in json.loads(text)["explanation"]
            clean = Image.new("RGB", (92, 56), "white")
            ImageDraw.Draw(clean).line([(4, 50), (32, 30), (57, 30), (87, 5)], fill="black", width=2)
            buffer = BytesIO()
            clean.save(buffer, format="PNG")
            return buffer.getvalue()

    monkeypatch.setattr(notes, "retry_delay", lambda *_: None)
    evidence = video_job(tmp_path, with_candidate=True)
    frame = tmp_path / "frames/board_aaaaaaaaaaaa.png"
    with Image.open(frame) as image:
        marked = image.copy()
    ImageDraw.Draw(marked).text((9, 8), "= 0", fill="black")
    marked.putpixel((10, 12), (0, 0, 0))
    marked.save(frame)
    client = WithRedraw(kind)
    for _ in range(2):
        assert notes.generate_notes(tmp_path, tmp_path / "state", client=client).name == "main.tex"
        for workspace in (tmp_path, tmp_path / "logical"):
            prose, graph = read_json(workspace / "notes.json")["chapters"][0]["blocks"]
            assert graph["kind"] == "illustration" and prose["figure_refs"] == [graph["id"]]
            assert resolve_generated_image(tmp_path, evidence, graph).is_file()
            crop = resolve_crop(tmp_path, evidence, "board", graph["illustration_crop_id"])
            assert read_json(crop.with_name("crop.json"))["verification"]["result"]["verdict"] == "fail"
            with pytest.raises(ValueError, match="screenshot"):
                resolve_crop(tmp_path, evidence, "board", graph["illustration_crop_id"], for_screenshot=True)
    assert client.crop_purposes == ["reconstruction"]
    assert client.calls == {"locate": 1, "verify": 1, "primary": 1, "logical": 1, "generate": 1, "check_generated": 1}
    invalid = read_json(tmp_path / "notes.json")
    invalid["chapters"][0]["blocks"][-1].update(kind="screenshot", generated_image_id="")
    scratch = tmp_path / "invalid-project"
    write_json(scratch / "evidence.json", evidence)
    with pytest.raises(rendering.RenderError, match="screenshot cleanliness"):
        rendering.write_project(scratch, invalid, asset_job=tmp_path)


@pytest.mark.parametrize("echo", [False, True], ids=["unavailable", "copied-source"])
def test_failed_redraw_does_not_publish_a_crop_with_neighboring_formulas(tmp_path, monkeypatch, echo):
    class CopiedSource(BoardMarginClient):
        def generate_image(self, instructions, text, *, images):
            return images[0][1].read_bytes()

    monkeypatch.setattr(notes, "retry_delay", lambda *_: None)
    video_job(tmp_path)
    client = CopiedSource() if echo else BoardMarginClient()
    assert notes.generate_notes(tmp_path, tmp_path / "state", client=client, order="chronological").name == "main.tex"
    output = read_json(tmp_path / "notes.json")
    assert [block["id"] for block in output["chapters"][0]["blocks"]] == ["explanation"]
    assert not output["chapters"][0]["blocks"][0]["figure_refs"]
    assert any("board" in issue["evidence_ids"] for issue in output["issues"])
    assert client.crop_purposes == ["reconstruction", "screenshot"]


def test_unbound_raster_remains_invalid_without_a_verified_source(tmp_path):
    evidence = video_job(tmp_path)
    client = BoardMarginClient()
    chapter = notes.default_outline(evidence)["chapters"][0]
    raw = client.complete("", notes._chapter_prompt(notes.chapter_context(evidence, chapter),
                                                   {"title": "Lecture"}, []))
    with pytest.raises(ValueError, match="Raster figures require an illustration ID"):
        LectureNotes.model_validate(raw)
    raw["chapters"][0]["blocks"][-1]["evidence_ids"] = ["missing"]
    with pytest.raises(ValueError):
        notes._validate_chapter_reply(raw, evidence, chapter, recovery=(tmp_path, client, tmp_path / "requests"))
    assert client.calls["locate"] == 0


def test_cleaner_cited_view_remains_available_as_a_screenshot_fallback(tmp_path, monkeypatch):
    class CleanerSecond(BoardMarginClient):
        def complete(self, instructions, text, schema=None, *, images=()):
            if schema == crop_validation.SOURCE_KIND_SCHEMA and json.loads(text)["frame"]["visual_id"] == "other":
                return DrawingClient.complete(self, instructions, text, schema, images=images)
            return super().complete(instructions, text, schema, images=images)

    monkeypatch.setattr(notes, "retry_delay", lambda *_: None)
    evidence = video_job(tmp_path)
    frames = tmp_path / "frames"
    (frames / "other_aaaaaaaaaaaa.png").write_bytes((frames / "board_aaaaaaaaaaaa.png").read_bytes())
    client = CleanerSecond()
    client.citations = ("board", "other")
    assert notes.generate_notes(tmp_path, tmp_path / "state", client=client, order="chronological").name == "main.tex"
    graph = read_json(tmp_path / "notes.json")["chapters"][0]["blocks"][-1]
    assert graph["kind"] == "screenshot" and graph["illustration_id"] == "other"
    assert resolve_crop(tmp_path, evidence, "other", graph["illustration_crop_id"], for_screenshot=True).is_file()


@pytest.mark.parametrize(("criterion", "defect"), [
    ("identity", "wrong_stage"), ("readability", "occluded"), ("completeness", "clipped_content"),
])
def test_board_clutter_does_not_excuse_missing_math(tmp_path, monkeypatch, criterion, defect):
    class IncompleteBoard(BoardMarginClient):
        def complete(self, instructions, text, schema=None, *, images=()):
            response = super().complete(instructions, text, schema, images=images)
            if schema == crop_validation.SOURCE_KIND_SCHEMA:
                response["checks"][criterion] = "fail"
                response["defects"].append(defect)
            return response

    monkeypatch.setattr(notes, "retry_delay", lambda *_: None)
    video_job(tmp_path)
    client = IncompleteBoard()
    assert notes.generate_notes(tmp_path, tmp_path / "state", client=client, order="chronological").name == "handoff"
    assert not (tmp_path / "illustration-crops").exists()
