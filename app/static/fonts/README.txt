Self-hosted offline fonts directory for NeuroScan AI.

To enable IBM Plex Sans and Source Serif 4 offline (zero runtime downloads):
Place the following .woff2 files in this folder (app/static/fonts/):
  - ibm-plex-sans-400.woff2
  - ibm-plex-sans-400-italic.woff2
  - ibm-plex-sans-500.woff2
  - ibm-plex-sans-600.woff2
  - source-serif-4-400.woff2
  - source-serif-4-600.woff2

Until those .woff2 files are placed here, css/tokens.css falls back cleanly to local
system fonts ("Segoe UI", system-ui, sans-serif and Georgia, "Times New Roman", serif)
with zero network requests.
