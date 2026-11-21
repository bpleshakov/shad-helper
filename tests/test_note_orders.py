import json
import shutil

import pymupdf
import pytest

from shad_helper import cli, notes, rendering
from shad_helper.anki_sources import load_lecture_sources
from shad_helper.jobs import NoteOrder, read_json, rendered_pdf, sha256_file, write_json


@pytest.fixture
def lecture(tmp_path):
    job = tmp_path / "job"
    write_json(job / "evidence.json", {
        "schema_version": 3, "title": "Математика", "media": {"duration": 1800, "path": "Lecture 2.1.mp4"},
        "segments": [{"id": "s1", "start": 5, "end": 60, "text": "Определение и пример."},
                     {"id": "s2", "start": 950, "end": 960, "text": "Продолжение определения."}],
    })
    return job


class Drafts:
    model = "test-model"

    def __init__(self):
        self.calls = []

    def complete(self, instructions, text, schema=None):
        chapter = json.loads(text)["chapter"]
        edition = "Первый" if instructions == notes.INSTRUCTIONS else "Второй"
        self.calls.append((instructions, chapter["id"]))
        topics = ([("a1", "Тема А"), ("b", "Тема Б")] if chapter["id"] == "ch001"
                  else [("a2", " тема   а ")])
        blocks = [{"id": key, "kind": "text", "topic": topic,
                   "content": f"{edition} конспект, блок {key}.",
                   "evidence_ids": ["s2" if key == "a2" else "s1"]} for key, topic in topics]
        return {"title": "Математика", "chapters": [{**chapter, "blocks": blocks}]}


def test_prompts_caches_and_manual_handoffs_are_independent(lecture):
    client = Drafts()
    notes.generate_notes(lecture, lecture, order="chronological", client=client)
    primary = lecture / "checkpoints/notes/ch001.json"
    saved = primary.read_bytes()
    assert notes.generate_notes(lecture, lecture, client=client) == lecture / "notes/chronological/main.tex"
    shared_prompt = notes._instructions(NoteOrder.LOGICAL, {"shared_figures": []})
    assert client.calls == [(prompt, chapter) for prompt in (notes.INSTRUCTIONS, shared_prompt)
                            for chapter in ("ch001", "ch002")]
    assert notes.INSTRUCTIONS.replace(notes._CHRONOLOGY, "") == notes.LOGICAL_INSTRUCTIONS
    assert "Сохраняй хронологический порядок" not in notes.LOGICAL_INSTRUCTIONS
    assert (lecture / "logical/checkpoints/notes/ch001.json").read_bytes() != saved
    notes.generate_notes(lecture, lecture, client=client)
    assert len(client.calls) == 4
    notes.generate_notes(lecture, lecture, manual=True)
    for order, instructions in zip(NoteOrder, (notes.INSTRUCTIONS, shared_prompt), strict=True):
        folder = order.workspace(lecture) / "handoff"
        assert (folder / "inputs/ch001/prompt.txt").read_text() == instructions
        assert f"--order {order}" in (folder / "README.txt").read_text()
    notes.generate_notes(lecture, lecture, client=client, rebuild=True, order="logical")
    assert client.calls[4:] == [(shared_prompt, ch) for ch in ("ch001", "ch002")]
    assert primary.read_bytes() == saved


@pytest.mark.skipif(not shutil.which("latexmk"), reason="Requires LuaLaTeX and latexmk")
def test_default_notes_command_builds_two_editable_projects_and_pdfs(lecture, monkeypatch):
    client = Drafts()
    monkeypatch.setattr("shad_helper.openai_client.PlanClient", lambda *args, **kwargs: client)
    assert cli.main(["notes", str(lecture)]) == 0
    assert {path.name for path in (lecture / "notes").iterdir()} == {"chronological", "logical"}
    assert rendered_pdf(lecture) == lecture / "notes/chronological/Lecture 2.1.pdf"
    for order, sections, ids, marker in (
        (NoteOrder.CHRONOLOGICAL, ["Тема А", "Тема Б", "тема а"], ["a1", "b", "a2"], "Первый"),
        (NoteOrder.LOGICAL, ["Тема А", "Тема Б"], ["a1", "a2", "b"], "Второй"),
    ):
        pdf = order.pdf(lecture)
        root = pdf.parent
        assert root == lecture / "notes" / order.value
        manifest = read_json(root / "project.json")
        main = (root / "main.tex").read_text()
        files = [file for file in manifest["tex_files"] if file.startswith("chapters/")]
        assert all(r"\input{" + file + "}" in main for file in files)
        assert [(root / file).read_text().splitlines()[0] for file in files] == [
            r"\section{" + title + "}" for title in sections]
        with pymupdf.open(pdf) as document:
            text = "".join(page.get_text() for page in document)
            assert text.count(marker) == 3
            assert [text.index(f"блок {key}.") for key in ids] == sorted(
                text.index(f"блок {key}.") for key in ids)
        mapping = load_lecture_sources(lecture, pdf, sha256_file(pdf))
        assert list(mapping["blocks"]) == ids
        assert mapping["blocks"]["a2"]["evidence_ids"] == ["s2"]
        assert read_json(root / "render-report.json")["status"] == "rendered"
    assert len(client.calls) == 4
    chronological_pdf = NoteOrder.CHRONOLOGICAL.pdf(lecture)
    chronological_hash = sha256_file(chronological_pdf)
    logical_pdf = NoteOrder.LOGICAL.pdf(lecture)
    section = logical_pdf.parent / "chapters/section-001.tex"
    section.write_text(section.read_text().replace("Второй конспект", "Ручная правка"))
    assert cli.main(["render", str(lecture), "--order", "logical"]) == 0
    with pymupdf.open(logical_pdf) as document:
        assert document[0].get_text().count("Ручная правка") == 2
    assert sha256_file(chronological_pdf) == chronological_hash
    assert len(client.calls) == 4


@pytest.mark.parametrize("selected, sibling", [("chronological", "logical"), ("logical", "chronological")])
def test_rebuild_preserves_other_edition(lecture, selected, sibling):
    for order in NoteOrder:
        order.project(lecture).mkdir(parents=True)
        (order.project(lecture) / "main.tex").write_text("% hand-edited source")
        order.pdf(lecture).write_bytes(b"saved PDF")
        old = order.workspace(lecture) / "notes"
        old.mkdir(parents=True, exist_ok=True)
        (old / "main.tex").write_text("% previous layout")
    shared = lecture / "illustration-crops/saved.json"
    write_json(shared, {"saved": True})
    kept = NoteOrder(sibling)
    paths = (kept.project(lecture) / "main.tex", kept.pdf(lecture), shared,
             kept.workspace(lecture) / "notes/main.tex")
    before = {path: path.read_bytes() for path in paths}

    notes.generate_notes(lecture, lecture, order=selected, client=Drafts(), rebuild=True)

    assert (lecture / "notes" / selected / "main.tex").is_file()
    assert not NoteOrder(selected).pdf(lecture).exists()
    assert not (NoteOrder(selected).workspace(lecture) / "notes/main.tex").exists()
    assert {path: path.read_bytes() for path in paths} == before


@pytest.mark.skipif(not shutil.which("latexmk"), reason="Requires LuaLaTeX and latexmk")
def test_render_copies_edited_legacy_projects_into_edition_folders(lecture):
    seed = lecture.with_name("seed")
    seed.mkdir()
    shutil.copy2(lecture / "evidence.json", seed / "evidence.json")
    notes.generate_notes(seed, seed, client=Drafts())
    edited = {}
    for order in NoteOrder:
        old = order.workspace(lecture) / "notes"
        old.parent.mkdir(exist_ok=True)
        order.project(seed).rename(old)
        section = old / "chapters/section-001.tex"
        edited[order] = section.read_text().replace("конспект", "источник")
        section.write_text(edited[order])
        (old / "unlisted.txt").write_text("old working file")

    assert rendering.render(lecture) == lecture / "notes/chronological/Lecture 2.1.pdf"
    for order in NoteOrder:
        root = lecture / "notes" / order.value
        assert (root / "chapters/section-001.tex").read_text() == edited[order]
        assert not (root / "unlisted.txt").exists()
        with pymupdf.open(order.pdf(lecture)) as document:
            assert "источник" in document[0].get_text()
        assert load_lecture_sources(lecture, order.pdf(lecture), sha256_file(order.pdf(lecture)))


@pytest.mark.parametrize("directory", ["notes", "notes/logical"])
def test_nested_project_stays_inside_job(lecture, directory):
    outside = lecture.with_name("outside")
    outside.mkdir()
    link = lecture / directory
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(outside, target_is_directory=True)
    with pytest.raises(rendering.RenderError, match="symbolic links"):
        rendering.write_project(lecture, {"title": "Лекция", "chapters": []}, order="logical")
    assert not list(outside.iterdir())


def test_default_import_binds_replies_before_cleanup_and_keeps_reviews_separate(lecture):
    notes.generate_notes(lecture, lecture, client=Drafts(), order="chronological")
    original = read_json(lecture / "notes.json")
    replies = lecture / "handoff/requests/import"
    for chapter in original["chapters"]:
        write_json(replies / f"{chapter['id']}.json", {**original, "chapters": [chapter],
                   "issues": [{"id": "detail", "description": "Уточнить условие", "evidence_ids": ["s1"]}]})
    write_json(lecture / "logical/outline.json",
               notes.default_outline(read_json(lecture / "evidence.json"), chunk_seconds=600))
    assert notes.generate_notes(lecture, lecture, imported=replies) == lecture / "notes/chronological/main.tex"
    assert not replies.exists()
    assert read_json(lecture / "logical/notes.json") == read_json(lecture / "notes.json")
    assert cli.main(["review", str(lecture), "--order", "logical", "--resolve", "detail",
                     "--resolution", "Условие проверено"]) == 0
    assert read_json(lecture / "logical/review.json")["ready"]
    assert not read_json(lecture / "review.json")["ready"]
    assert (lecture / "logical/review-resolutions.json").is_file()
    assert not (lecture / "review-resolutions.json").exists()


def test_logical_figure_returns_to_its_topic_with_its_reference(lecture):
    data = {"title": "Лекция", "chapters": [
        {"id": "ch1", "start": 0, "title": "Векторы", "blocks": [
            {"id": "vectors", "kind": "text", "content": "Сложение векторов.", "figure_refs": ["fig"]},
            {"id": "sets", "kind": "text", "topic": "Множества", "content": "Объединение."}]},
        {"id": "ch2", "start": 900, "title": "Другой интервал", "blocks": [
            {"id": "fig", "kind": "diagram", "topic": " векторы ",
             "content": r"\draw[->] (0,0) -- (1,1);", "caption": "Сложение"}]}]}
    root = rendering.write_project(lecture, data, order="logical").parent
    blocks = read_json(root / "project.json")["source_blocks"]
    assert [(block["id"], block["topic"]) for block in blocks] == [
        ("vectors", "Векторы"), ("fig", "Векторы"), ("sets", "Множества")]
    section = (root / "chapters/section-001.tex").read_text()
    assert r"\ref{fig:fig}" in section and r"\label{fig:fig}" in section


@pytest.mark.parametrize("kind", ["diagram", "text"])
def test_logical_topics_follow_first_appearance_including_a_leading_figure(lecture, kind):
    drawing = r"\draw (0,0) -- (1,1);"
    blocks = [{"id": "first", "kind": "diagram", "topic": "А", "content": drawing},
              {"id": "other", "kind": kind, "topic": "Б", "content": drawing if kind == "diagram" else "Блок."},
              {"id": "last", "kind": kind, "topic": "А", "content": drawing if kind == "diagram" else "Текст."}]
    data = {"title": "Лекция", "chapters": [
        {"id": "ch1", "start": 0, "title": "Глава", "blocks": blocks}]}
    root = rendering.write_project(lecture, data, order="logical").parent
    sources = read_json(root / "project.json")["source_blocks"]
    assert [(block["id"], block["topic"]) for block in sources] == [
        ("first", "А"), ("last", "А"), ("other", "Б")]


def test_logical_handoff_never_renders_stale_projects(lecture, monkeypatch):
    client = Drafts()
    notes.generate_notes(lecture, lecture, client=client)
    (lecture / "logical/checkpoints/notes/ch002.json").unlink()
    monkeypatch.setattr("shad_helper.openai_client.PlanClient", lambda *args, **kwargs: client)
    monkeypatch.setattr(client, "complete", lambda *args, **kwargs: {})
    monkeypatch.setattr(notes.time, "sleep", lambda _: None)
    monkeypatch.setattr(rendering, "render", lambda *args, **kwargs: pytest.fail("stale render"))
    assert cli.main(["notes", str(lecture)]) == 1
    assert read_json(lecture / "logical/handoff/run.json")["status"] == "handoff"
    assert read_json(lecture / "handoff/run.json")["status"] == "completed"
