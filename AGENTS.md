# Repository instructions

- Target CPU execution on 64-bit Windows with 16 GB RAM for local development and retrieval. Use a hosted CUDA runtime for Qwen inference.
- Implement and evaluate SmolVLM-256M-Instruct before adding SmolVLM-500M-Instruct.
- Keep vision inference, evidence retrieval, report generation, FastAPI, and the React dashboard in their respective directories.
- In reports, distinguish image observations, model severity estimates, and retrieved evidence. Cite guidelines and cases, and make uncertainty and image limitations visible.
- Keep maintenance priorities and decisions subject to human inspector review and approval.
- Keep local inspection material, model weights, generated reports, and credentials out of version control.
- Derive inspection ownership from the authenticated engineer session for all reads, writes, exports, review updates, and idempotency keys.
- Keep administrator operations separate from inspection contents. Assign legacy record ownership only through a deliberate, audited operation.
- Use secure same-origin cookies and verified CSRF protection for mutations. Keep local HTTP on loopback, and use temporary databases and credentials for tests.
- In remote GPU mode, send only prepared image pixels and the approved prompt selector to the configured verified-HTTPS worker. Keep checkpoint identity, observation validation, severity, RAG and ownership under the application controls.
- Keep GPU credentials server-side. Use only provider-approved and appropriately licensed or permission-cleared images for hosted testing.
