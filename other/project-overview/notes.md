# LSM · The big picture

A calm, offline-friendly project map of the **whole LSM-Project2 repository**. This is intentionally a learning/navigation tool, **not** a new results dashboard.

## Install in your VS Code repository

Copy the complete `project_overview/` folder into the root of `LSM-Project2/`:

```text
LSM-Project2/
├── ParallelImplementation.py
├── communication/
├── amdahl/
├── allgather_node_balance/
└── project_overview/
    ├── index.html
    ├── project_data.json
    ├── update_dashboard.py
    └── README.md
```

Open `project_overview/index.html` in **your web browser** (double-click it in File Explorer, or open with a browser from VS Code). No server, npm, or Python package installation is required to **view** it.

The linked source files are relative to the project root and will work when you place `project_overview/` there. If a browser cannot open a `.py` or `.md` link, use the displayed relative path to find it in VS Code.

## How to update it after teammates finish Ring / 2D

1. Update `project_data.json` with the **actual** new measured results and evidence paths. Keep the existing IDs (`scheme`, `overlap`, `ring_updates`, `grid_updates`) where possible.
2. From the repository root, run:

   ```powershell
   python .\project_overview\update_dashboard.py
   ```

3. Refresh `index.html` in your browser. Commit **both** `project_data.json` and `index.html` to Git.

The update script embeds the latest JSON data in the HTML because browsers do not reliably allow `fetch()` from local files opened with `file://`. This is why the dashboard works offline while maintaining JSON as the editable source of truth.

## Source scope and caveats

- Mapped against the supplied **LSM-Project2 repository ZIP** and the experiment READMEs/code it contains, particularly `docs/README.md`, `communication/README.md`, `memory/README.md`, `cache/README.md`, `amdahl/README.md` and the other referenced folders.
- Added the **four** new Allgatherv node-placement and MPI-algorithm experiments from your verified terminal outputs and the corresponding staged `allgather_node_balance/` code/results (commit `1d530e8`). Those were not in the older repository ZIP.
- Ring and 2D **follow-up findings after the weekend are explicitly pending**. The map does not claim to include them yet.
- `system_default` and forced Bruck had similar timing, but that does **not** identify Open MPI's actual automatically selected algorithm. All claims involving physical-node effects are explicitly empirical or qualified.
- If a claim needs scrutiny, open its source link and refer to raw CSVs, plots, job settings and limitations. The dashboard deliberately doesn't duplicate all measurements.

## Design philosophy

- Homepage: **one question, three implementations, three takeaways**.
- Investigations: group by theme, with search; open **one** at a time.
- Original evidence stays in the corresponding experiment folders.
- Teammate updates expand existing cards instead of growing the homepage.
