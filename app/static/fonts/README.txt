Self-hosted offline fonts directory for NeuroScan AI (Oracle Redwood Analytics Design System).

To bundle OracleSansVF locally (zero runtime CDN requests):
Place the variable font file in this folder (app/static/fonts/):
  - oracle-sans-vf.woff2

Then uncomment the url("/static/fonts/oracle-sans-vf.woff2") entry in app/static/css/tokens.css.

Until that .woff2 file is placed here, css/tokens.css resolves local("Oracle Sans")
if installed on the OS and falls back cleanly to -apple-system, BlinkMacSystemFont,
"Segoe UI", "Helvetica Neue", sans-serif with zero network requests and zero 404 errors.
