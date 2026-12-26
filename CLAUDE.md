# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

This repository hosts Samantha Pease's personal website built with Astro (static output), deployed to GitHub Pages via `.github/workflows/deploy-astro.yml`.

## Commands

```bash
npm run dev      # local dev server (hot reload)
npm run build    # production build → dist/
npm run preview  # serve the dist/ build locally
```

No lint or test scripts exist. After any structural or route change, run `npm run build` and confirm the route list in the build output.

## Architecture

**Framework:** Astro 6, static output (`output: "static"`), Node ≥ 22.12.

**Content pipeline:**
- Markdown files in `src/content/blog/*.md` are the single source of truth for writeups.
- Loaded via the `blog` content collection defined in `src/content.config.ts`.
- Required frontmatter: `title`, `description`, `date`. Optional: `tags[]`, `draft` (default `false`). Posts with `draft: true` are excluded from all routes.
- Private drafts live in `src/content/blog/drafts/`, which is gitignored (the repo is public). The collection glob picks them up, so they render in local dev/builds at `/project-writeups/drafts/<name>/`, but CI never sees them. To publish, move the file up into `src/content/blog/` (this changes its slug) and commit.
- Math is supported in markdown via `remark-math` + `rehype-katex`. KaTeX CSS is injected per-page via a `<slot name="head">` in the writeup detail template.

**Routes (canonical):**
- `/` — homepage, rendered by `src/pages/index.astro` (with `fullBleed`) using `src/components/HomeContent.astro`. It is a timeline: a hero (`#about`) then sections Now (`#research`), Before (`#math`), Built (`#projects`), Taught (`#teaching`), Otherwise (`#interests`). Keep those ids; outside links point at them. Each entry has a year, a title link, a one-line description and an optional 190×127 side thumbnail from `public/home/`. Project titles link straight to their write-up or file (slides, PDF); the full teaching list with syllabus links sits in a `<details>`. Avoid Bootstrap class names (`.row`, `.mark`, `.label`, `.figure`) in new markup: Bootstrap 4 is loaded globally and would restyle them.
- `/project-writeups/` — writeup index, `src/pages/project-writeups/index.astro`.
- `/project-writeups/[...slug]/` — detail page, `src/pages/project-writeups/[...slug].astro`. Slug is the filename without `.md`.
- Short-form redirects (`/barselo`, etc.) are declared in `astro.config.mjs` and must be kept in sync when slugs change.

**Private page:** `/attic/` is not an Astro route. The deploy workflow copies it into `dist/` from the `attic` branch, which another repo overwrites with encrypted files. Do not edit or merge that branch, link to `/attic/`, or list it in a sitemap or `robots.txt`.

**Intentionally removed routes:** `src/pages/blog` and `src/pages/projects`. Do not reintroduce them.

**Layout system:**
- `src/layouts/BaseLayout.astro` is the single layout shell. Props: `title` (required), `description`, `fullBleed` (bool, skips the `site-shell` max-width wrapper), `navLinks` (array of `{href, label}`).
- The nav shows the root-system mark and name (linking home) on the left and the default `navLinks` (Write-ups, Dissertation Formalization) on the right, on every page; no page currently overrides it. The blueprint link points to https://sampease.github.io/GSpinGGP/, served by GitHub Pages from the separate `SamPease/GSpinGGP` repo — do not create an Astro route or redirect at `/GSpinGGP` or `/gspinggp`, it would collide.
- The dissertation entry's thumbnail (`#gspinggp-graph`) is a live render of the GSpinGGP blueprint's dependency graph: an inline script in `HomeContent.astro` fetches `https://sampease.github.io/GSpinGGP/blueprint/dep_graph_document.html`, extracts the DOT source from its `renderDot(`...`)` call, renders it left-to-right with the blueprint's own `js/d3.min.js`, `js/hpcc.min.js` and `js/d3-graphviz.js` (lazy-loaded on scroll), and sets the SVG viewBox to frame the dense left part. The box is a link to the full graph and is not interactive. `public/home/thumb-depgraph.png` is a static fallback shown until the live graph renders or if it fails; it can go stale.
- BaseLayout also owns the site-wide footer, the favicon (`/favicon.svg`, the B2 root-system mark on a light rounded square), and Open Graph/Twitter meta tags (`og:image` and `twitter:image` point at `/home/share.jpg`, a square crop of the homepage photo). It forces `body { padding: 0 }` because `resume.min.css` adds a 17rem left padding on desktop from the old sidebar theme.
- `src/components/RootMark.astro` is the site mark: the B2 root system (short roots ±e1, ±e2 in blue; long roots ±e1±e2 in yellow, √2 longer). Used in the nav, the footer and as a badge on the homepage portrait. Keep the long:short length ratio at √2.
- CSS design tokens are defined as CSS custom properties on `:root` in BaseLayout. The palette (from the homepage photo): `--paper`, `--ink`, `--muted`, `--line`, `--blue`, `--sun`, `--leaf`, `--rose`. Older names (`--deep-ink`, `--panel`, `--border`, `--accent`, `--accent-strong`) are kept as aliases for the write-up pages. Use these for any new styled elements.
- Fonts: **Newsreader** (serif, headings via `:global(h1–h4)`, including italic for the timeline labels), **Manrope** (sans-serif, body). Both loaded from Google Fonts in BaseLayout.

**Static assets (`public/`):**
- `Samantha-Pease-CV.pdf` is the CV linked from the homepage. It is exported from the private Resume repo (`resumes/CV 2026-10 Pivotal.pdf` as of Nov 2026); to update, copy the new export over this file and keep the name so the link stays stable. Never publish a CV that shows a phone number or home address.
- Only `bootstrap.min.css` and `resume.min.css` are loaded globally via BaseLayout (their utility classes — `lead`, `mb-*`, `resume-section`, etc. — are used throughout). `jquery.min.js` and `bootstrap.bundle.min.js` exist in `public/` solely because the standalone `TransAdviceAgent.html` page loads them — do not delete them or add them to layouts. Other legacy assets (Font Awesome, academicons, jquery.easing, resume.min.js, old resume PDFs) were removed.
- Use absolute paths (`/pruv.pdf`) for assets in Astro component markup — there is no `<base>` tag. URL-encode spaces in filenames (`/Calc%201%20Syllabus.doc`). Add `is:inline` on `<script>` tags that reference public assets to avoid bundling errors.
- Raw `<script>` blocks inside markdown writeups are passed through to the built HTML and do execute (e.g. the iframe auto-resizer in `trans-advice-agent.md`).

**TOC generation:** The writeup detail page builds a TOC from `h2` headings only (via `render()` headings output). Maintain `##` section headings in markdown to keep TOC links stable. When a writeup has no `h2` headings there is no TOC, and the article spans the full width (`.writeup-shell.no-toc`); this lets wide embeds such as the neuron explorer fit.

**Neuron explorer (`olmo3-neuron-explorer`):** a standalone page at `public/neuron-explorer/index.html`, embedded by `src/content/blog/olmo3-neuron-explorer.md`, which also holds the Olmo 3 methods section (h3/h4 headings only, so the page has no TOC and the embed stays full width; figures in `public/neuron-explorer/figures/`). The explorer lazy-loads its committed data from `public/neuron-explorer/data/` (`index.json` + `n/<id>.json`, ~60 MB). To update the data, re-run `node scripts/sync-neuron-explorer.mjs <bundle dir>` (the bundle is built in the private weird-data repo) and commit the result. The default opening neuron is `DEFAULT_NEURON` in the page, overridable by `meta.default_neuron` in the bundle.

## Editing Guidance

- Astro 7's `compressHTML` drops a newline-only gap before an inline tag, so `was\n<a ...>` renders as "was<a". In `.astro` markup, keep the space and the opening inline tag (`<a>`, `<em>`, …) on the same line.

- Prefer minimal diffs; avoid broad refactors unless requested.
- Preserve markdown content and heading text unless specifically asked to rewrite — heading text changes break TOC anchor links.
- When adding a new writeup: create `src/content/blog/<slug>.md` with required frontmatter, and add a redirect entry in `astro.config.mjs` if a short URL is desired.
- When adding new nav links, update the `navLinks` default in `BaseLayout.astro`.

## Handoff Rule

When new constraints or architectural decisions are made, update **this file** (`CLAUDE.md`) in the same change so future agents inherit current repo reality.