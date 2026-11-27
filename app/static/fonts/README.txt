Self-hosted offline fonts directory for NeuroScan AI (InternDicom Design System).

To bundle Mona Sans offline (zero runtime CDN requests):
Place the following .woff2 files in this folder (app/static/fonts/):
  - mona-sans-400.woff2
  - mona-sans-500.woff2
  - mona-sans-600.woff2
  - mona-sans-700.woff2

Then uncomment the url("/static/fonts/...") entries in app/static/css/tokens.css.

Until those .woff2 files are placed here, css/tokens.css resolves local("Mona Sans")
if installed on the OS and falls back cleanly to "Helvetica Neue", Helvetica, Arial,
"Segoe UI", system-ui, sans-serif with zero network requests and zero 404 console errors.
