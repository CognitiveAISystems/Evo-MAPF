# Evo-MAPF project page

This directory contains the project page source and recorded replays. The [project-page branch](https://github.com/CognitiveAISystems/Evo-MAPF/tree/project-page) contains the static site for the initial release. Run the following commands in this directory with Node.js 22 and Python 3 installed.

```bash
npm ci
npm run dev
npm run build
```

The [Pages workflow](../.github/workflows/deploy-pages.yml) checks changes to the site. With GitHub Actions selected as the Pages source, it publishes changes from `main`. To preview the deployed path locally, run `VITE_BASE_PATH=/Evo-MAPF/ npm run build` followed by `VITE_BASE_PATH=/Evo-MAPF/ npm run preview`.

For a production smoke test, install Playwright's Chromium browser and run `npm run test:deployment -- <site-url>`. Add `--webkit` and install Playwright's WebKit browser to check the phone layout.

The results section shows the six benchmark maps from Figure 4 of the paper. The replay catalogue loads separately.
