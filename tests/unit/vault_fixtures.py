"""Small synthetic org-roam vault shared by the vault tests."""

from __future__ import annotations

from pathlib import Path

ACOUSTICS_ID = "aaaa-1111"
DLA_ID = "bbbb-2222"
SPEC_ID = "cccc-3333"
SPEC_HEADING_ID = "cccc-4444"
JOURNAL_ID = "dddd-5555"

FILES: dict[str, str] = {
    "projects/acoustics_lab.org": f""":PROPERTIES:
:ID:       {ACOUSTICS_ID}
:ROAM_ALIASES: "ALAB"
:END:
#+title: Acoustics Lab
#+filetags: :project:acoustics:

* Overview
The lab runs ASTM E336 field tests. See [[id:{DLA_ID}][the DLA tool]].
* Equipment
Sound level meters and a dodecahedron source.
""",
    "projects/dla_tool.org": f""":PROPERTIES:
:ID:       {DLA_ID}
:END:
#+title: Drawings to Acoustics
#+filetags: :project:

* Purpose
Turns drawings into acoustic models.
""",
    "projects/spec.org": f""":PROPERTIES:
:ID:       {SPEC_ID}
:END:
#+title: Spec Draft
#+filetags: project

* TODO Intro :draft:
Mentions Acoustics Lab without linking. Also [[id:dead-0000][a dead link]].
* Details
:PROPERTIES:
:ID:       {SPEC_HEADING_ID}
:END:
# This is a markdown heading inside org
#+begin_src python
print("Acoustics Lab inside a code block should not count")
#+end_src
[[roam:Missing Note]] and [[file:/Users/someone/elsewhere.org][absolute]].
""",
    "journal/2026-11-02.org": f""":PROPERTIES:
:ID:       {JOURNAL_ID}
:END:
#+title: 2026-11-02

* Notes
Worked on [[roam:Acoustics Lab]] today. ALAB booked for Friday.
Also drawings to acoustics came up.
""",
    "journal/2026-11-03.org": """#+title: 2026-11-03

* Notes
Nothing linked here, but Spec Draft came up.
""",
    "engineering-hub/outputs/note-reviews/old-review.org": f"""#+title: review
[[id:{ACOUSTICS_ID}][should be ignored]]
""",
}


def make_vault(root: Path) -> Path:
    for rel, text in FILES.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root
