# Ingest Synthesis Summary

Mode: new. Precedence: ADR > SPEC > PRD > DOC. Entry point for gsd-roadmapper.

## Documents (8)
- ADR: 0
- SPEC: 2 (docs/06-target-architecture.md, docs/07-storage-and-models.md)
- PRD: 2 (docs/02-feature-set.md; docs/04-milestones-and-gates.md via manifest override from UNKNOWN)
- DOC: 4 (docs/01-project-plan.md, docs/03-roadmap.md, docs/05-progression-and-refinement.md, docs/08-runtime-sidecar-and-vision-flows.md)
- UNKNOWN: 0 remaining

## Intel files
- Decisions locked: 0 (no ADRs) -> C:/dev/comic_forge/.planning/intel/decisions.md
- Requirements: 12 -> C:/dev/comic_forge/.planning/intel/requirements.md
  - From docs/02: REQ-input-list-batch-ingestion, REQ-direct-restore, REQ-hybrid-composite, REQ-local-ocr-translation, REQ-output-packaging-qa, REQ-desktop-ui-storage
  - From docs/04: REQ-m1-geometry-storage-restore-mvp, REQ-m2-onnx-manifest-device-profiles, REQ-m3-desktop-ui, REQ-m4-hybrid-alignment-inpainting, REQ-m5-local-translation-typesetting, REQ-m6-v1-release-clean-uninstall
- Constraints: 23 (nfr 16, protocol 4, schema 3, api-contract 0) -> C:/dev/comic_forge/.planning/intel/constraints.md. Includes 6 entries from CLAUDE.md Hard Rules.
- Context topics: 7 -> C:/dev/comic_forge/.planning/intel/context.md

## Conflicts
- 0 blockers, 4 warnings, 9 info (0 competing PRD variants, 2 SPEC-over-lower auto-resolutions)
- Warnings: .cbr output capability, unpinned TFM/OpenCvSharp version, translation languages unspecified, copyrighted fixtures
- Detail: C:/dev/comic_forge/.planning/INGEST-CONFLICTS.md
