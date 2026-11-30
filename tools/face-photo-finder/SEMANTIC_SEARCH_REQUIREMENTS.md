# Requirements: Semantic Photo Search

Status: Proposed — requirements only; no implementation authorized by this document.
Project: Face Photo Finder
Target branch: `feature/face-photo-finder`
Date: 2026-11-30

## 1. Purpose

Extend Face Photo Finder's existing local Python application and web gallery to find photos by their visual content using natural-language queries. The motivating use case is finding an older photo of the user's computer when the desk was clean, even when no descriptive filename, album, or manual tag exists.

## 2. Goals and scope

- Add text-to-image semantic retrieval across the existing indexed photo collection.
- Preserve face recognition, identity management, timeline, albums, GPS/location, NSFW classification, and existing gallery workflows.
- Run inference, indexing, and retrieval locally by default, without sending photos, embeddings, or search queries to external services.
- Reuse the existing SQLite catalog, photo fingerprints, incremental scanning, background processing, and web-gallery patterns where practical.
- Support optional intersection with existing metadata filters (person, date, album, location, media kind, NSFW visibility), without replacing those filters.

Out of scope for the initial release: generating or editing images, cloud search services, video scene indexing, and training a custom vision-language model.

## 3. Functional requirements

### FR-01: Natural-language query
Provide a search input in the existing web gallery that accepts free-form descriptions such as “my computer on a clean desk,” “a black computer with two monitors,” or “photos of a dog on the couch.” Submitting a query returns ranked existing photo results. Empty queries do not trigger semantic search.

### FR-02: Whole-image embeddings
Compute a general-purpose image embedding for each eligible cataloged photo using a locally executed text-image model (evaluate CLIP/SigLIP or an equivalent). This is separate from the current specialized artwork classifier and biometric face embeddings. Store model identifier/version, embedding dimension, preprocessing version, and per-photo indexing status.

### FR-03: Text-image similarity ranking
Encode the user's query with the corresponding text encoder, compare against image embeddings, rank by similarity, and display thumbnails, original photo access, and an understandable relevance ordering. Do not present similarity as a calibrated probability or claim a literal confidence percentage unless validated.

### FR-04: Existing filter integration
Allow semantic results to be narrowed using supported gallery filters, including known people, capture-date range, albums, locations, image types, and NSFW visibility. Apply the existing privacy and safety visibility rules to search results as well as normal gallery views. Preserve normal search behavior when semantic search is not selected.

### FR-05: Incremental indexing
Index new or changed photos after normal catalog processing, reuse embeddings for unchanged files, and invalidate embeddings when image content, preprocessing, or model version changes. Do not rewrite source images. Handle moved/deleted/unavailable files according to the existing catalog lifecycle.

### FR-06: Background work and progress
Initial indexing runs as a bounded, resumable background task with progress reporting, pause/cancel where feasible, and no requirement to keep the browser tab open. Searches should remain usable against the portion already indexed. Throttle CPU/GPU and memory use to avoid disrupting existing scans and the web gallery.

### FR-07: Result inspection
Display ranked results using existing thumbnail/gallery and viewer components. Support opening the original photo and navigating back to search results without losing the query or filters. Show clear empty, partially indexed, model unavailable, and error states.

### FR-08: Local model management
Document the selected model's license, download size, runtime dependencies, hardware requirements, and initial model acquisition. Model downloads may require network access, but no photo data or queries may be uploaded. Permit an explicit offline model-install path. Prefer reuse of installed dependencies when technically sound.

### FR-09: Search quality and limitations
Test representative object, scene, and relational descriptions, including the clean-versus-cluttered desk example. Recognize that general-purpose embeddings may not reliably distinguish subtle cleanliness or object relationships. If ranking quality is insufficient, investigate optional local reranking of top candidates; do not promise exact natural-language understanding.

### FR-10: Maintenance and recovery
Support rebuilding semantic embeddings independently of the biometric database. Make schema migrations backward-compatible and provide recovery from interrupted indexing or incompatible model versions. Never delete source photos as part of indexing or reset.

## 4. Nonfunctional requirements

- **Privacy:** all photo analysis, text encoding, similarity search, and metadata storage are local; no telemetry or cloud inference by default.
- **Compatibility:** retain existing Python/web-gallery launch methods and current face-catalog behavior.
- **Performance:** benchmark indexing throughput, query latency, peak memory, and disk footprint on the target machine before setting acceptance thresholds. Avoid loading all full-resolution images into memory.
- **Security:** treat query text and filenames as untrusted; parameterize SQLite operations and avoid exposing filesystem paths or raw data unnecessarily in the web UI.
- **Reliability:** one corrupt or unsupported image must not abort the batch; record per-photo failures and allow retries.
- **Maintainability:** isolate model adapter, indexing/storage, retrieval, and UI integration; include automated tests.

## 5. Proposed implementation approach (subject to code review)

1. Inspect existing catalog schema, scanner, model management, web server, and gallery search/filter APIs.
2. Select and benchmark a local text-image model, including retrieval quality for clean/cluttered desks.
3. Add a versioned embedding table or sidecar index keyed to the existing image catalog and fingerprints; choose exact/approximate nearest-neighbor strategy based on library size and measured latency.
4. Integrate incremental background embedding jobs with existing scan scheduling.
5. Add semantic query endpoint and gallery controls, reusing current thumbnails, viewer, and filters.
6. Add migration, progress, diagnostics, tests, and setup documentation.

## 6. Acceptance criteria

- A user can enter “my computer on a clean desk” in the existing web gallery and receive ranked photo candidates without manually tagging those photos.
- The same search can be combined with at least one existing metadata filter, with no unrelated excluded photos leaking into results.
- New photos become searchable after indexing; unchanged photos are not unnecessarily re-embedded.
- Closing and reopening the gallery does not discard the semantic index.
- Existing face recognition, identity workflows, albums, timeline, location, and NSFW controls continue functioning.
- An interrupted initial indexing job can resume without corrupting the catalog or changing original photos.
- Tests cover indexing invalidation, ranking, filters, empty states, model unavailability, and privacy constraints.
- The README explains setup, model download/offline installation, disk/resource costs, and known quality limitations.

## 7. Open decisions

- Which local model provides the best quality/performance tradeoff on the actual machine?
- How many photos are in the collection, and what are acceptable initial indexing time and disk costs?
- Should semantic search live in the Timeline search area, a dedicated Search tab, or both?
- Is optional second-stage reranking necessary for cleanliness and more complex relationships?
- Which indexing controls should be exposed in Settings?

These are design decisions for implementation planning, not blockers to recording the requirements.


## 8. OCR text extraction and full-text search (additional feature)

### OCR-01: Detect and extract visible text
For cataloged images containing readable text (such as receipts, documents, signs, labels, screenshots, and computer displays), run an offline OCR engine to extract text. Preserve useful line breaks and reading order where possible. OCR failures or images without recognizable text must not block photo indexing.

### OCR-02: Adjacent plain-text sidecar
**Preferred storage:** embed extracted OCR text into image metadata, using XMP where safely supported by the format and available tooling, so the text travels with the image. Keep a searchable copy in SQLite FTS5. Where embedded metadata is unsupported, unsafe, or unwritable, retain the text in SQLite and optionally offer a collision-safe UTF-8 sidecar. Never overwrite unrelated or user-authored sidecars.

### OCR-02A: Safe metadata writing and verification
Metadata writing must be opt-in/configurable, preserve image pixels, dimensions, orientation, and pre-existing metadata, and use atomic replacement or equivalent recovery safeguards. Verify the modified image decodes correctly before accepting the write; keep a recoverable original on failure. Avoid endless reindexing caused solely by application-authored metadata changes. Document format-specific support and compatibility limitations, including applications that may ignore OCR XMP fields.

### OCR-03: Indexed text retrieval
Index OCR content in SQLite FTS5 (or an equivalently suitable local full-text index) linked to the existing photo catalog. Support keyword and quoted-phrase search and return the matching photos, ideally with short highlighted text snippets. Embedded metadata or sidecar creation must not be required for OCR search to work.

### OCR-04: Unified search
Expose OCR text search alongside semantic visual search and existing people/metadata filters. Support choosing text-only, visual-only, or combined searches with clearly defined ranking and filter semantics; do not assume a text-image similarity score is directly comparable to an FTS score.

### OCR-05: Incremental processing and consistency
Cache OCR output using image fingerprints and OCR engine/version. Reprocess new or changed images; avoid rerunning unchanged images. Handle renamed, moved, deleted, and unavailable images consistently with the catalog and sidecar ownership policy. Never delete or modify user-authored text files.

### OCR-06: Privacy, safety, and performance
OCR processing and text search must work locally, without uploading image content or extracted text. Treat extracted text as potentially sensitive, restrict exposure to the same local access controls as photos, and sanitize displayed snippets. Use bounded background processing and provide progress and error reporting.

### OCR-07: Quality and language support
Evaluate an offline OCR engine for printed text, screenshots, rotated photos, and receipts. Record supported languages and document limitations for handwriting, poor focus, perspective distortion, and small text. Allow later expansion to multilingual OCR without requiring a new database architecture.

### OCR acceptance criteria
- A photo containing a known test phrase is discoverable through a text query even if its filename and tags do not contain that phrase.
- When metadata embedding is enabled and supported, OCR text is written to an appropriate metadata field, and the resulting image remains readable with its original visual content and orientation intact.
- For unsupported or read-only formats, the SQLite OCR index remains usable; optional sidecar fallback must be non-destructive.
- Existing user-created text files remain unchanged, including in filename-collision cases.
- Existing image metadata is preserved, and metadata-write failures do not destroy or corrupt originals.
- Reopening the application retains the OCR index; unchanged photos do not require repeated OCR.
- Text search respects existing gallery visibility and metadata filters.
- OCR failure, read-only directories, and interrupted background indexing do not corrupt the photo catalog or source files.
- Automated tests cover phrase matching, sidecar collisions, incremental invalidation, and sensitive-text display handling.
