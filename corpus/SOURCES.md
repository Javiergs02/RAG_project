# Document corpus

The PDFs used to build and evaluate the RAG system are **not stored in this repository**. They are
downloaded, with their SHA-256 verified, by:

```bash
python scripts/download_corpus.py     # saves them in data/corpus/ (ignored by git)
```

Only documents under a licence that allows copying and redistribution with attribution are used.
Each licence was read in the PDF itself, not just on the publisher's website. The files are used
unmodified, only to extract text and build a search index.

## English corpus: KiCad 10.0 manuals

| File | Pages | Source |
| --- | --- | --- |
| `en/getting_started_in_kicad.pdf` | 62 | <https://docs.kicad.org/10.0/en/getting_started_in_kicad/getting_started_in_kicad.pdf> |
| `en/kicad.pdf` | 55 | <https://docs.kicad.org/10.0/en/kicad/kicad.pdf> |
| `en/eeschema.pdf` | 303 | <https://docs.kicad.org/10.0/en/eeschema/eeschema.pdf> |
| `en/pcbnew.pdf` | 328 | <https://docs.kicad.org/10.0/en/pcbnew/pcbnew.pdf> |

- **Author:** The KiCad Documentation Contributors.
- **Licence:** GNU General Public License v3 or later, **or** Creative Commons Attribution 3.0 or
  later, at the user's choice. (Copyright page of each manual.) This project uses them under
  **CC BY 3.0**.

KiCad also publishes `/es/` PDFs, but they are untranslated English, so they are not used.

## Spanish document: INTEF Arduino guide

| File | Pages | Source |
| --- | --- | --- |
| `es/intef_arduino.pdf` | 7 | <https://intef.es/wp-content/uploads/2023/01/Arduino.pdf> |

- **Title:** *Arduino: tecnología y creatividad en tus manos* (Nº 95), by Juan Luis Carrillo Arroyo.
- **Publisher:** Instituto Nacional de Tecnologías Educativas y de Formación del Profesorado
  (INTEF), Recursos Educativos Digitales, February 2023.
- **Licence:** Creative Commons Attribution-ShareAlike 4.0 International
  (<https://creativecommons.org/licenses/by-sa/4.0/>).

It is too short to be the main corpus; it is reserved for the multilingual-embeddings experiment.

## Considered and rejected

| Candidate | Reason |
| --- | --- |
| Raspberry Pi PDF datasheets | CC BY-ND 4.0 (no derivative works). |
| Prusa printer handbooks | © Prusa Research; no open licence found. |
| Marlin documentation | Contradictory licence information (CC BY 4.0 vs GPL-3.0). |
| `catedu.es` books, Arduino Project Book | Non-commercial (NC) licences. |
| Medical simulator manuals (previous version of this project) | Copyright. |
