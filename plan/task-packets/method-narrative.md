# Method narrative revision — 2026-12-02
Scope expanded by user to all Section3 subsections, excluding the task description before3.1. Preserve title, subsection structure, figures and core equations. Relocate concrete encoder/decoder/head initialization settings to Experimental Setup; do not change their values or training code.
Reference: user-supplied WFTNET.pdf Sections3.2–3.3 as an example of explanation by model roles and information flow. Do not copy text or transfer wavelet/Fourier mechanisms.
Argument chain: local patch history -> horizon-dependent need for retrieval -> query context and horizon identity -> learned locations and attention -> ordered quantile construction -> common historical correction -> joint quantile training.
Reject code-shaped tensor inventories, unsupported denoising/accuracy claims, claims that the MLP explicitly mixes patch positions, or a claim of joint multivariate distribution modeling.
Sources: current main.tex; local patch/residual-MLP/deformable attention/quantile head and correction implementations; WFTNET PDF.
Verification: frozen task prefix/equations/tables/figures; exact scope of relocated settings; prose style check; independent read-only method review; compilation, PDF text and render check. Existing single-file workflow retained.
