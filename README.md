# Acheron Nexus

Domain-specific RAG assistant for **bioelectricity and biomedical research**. Collects papers from PubMed, bioRxiv, arXiv, and PhysioNet, and grounds itself further in curated protein, structure, genomic, and regulatory data from UniProt, RCSB PDB, the AlphaFold Protein Structure Database, NCBI Gene, SubtiWiki (*B. subtilis*), and PlanMine (*S. mediterranea*), then indexes everything into a vector store and answers natural-language queries with grounded, cited responses. It can also simulate a gene knockdown from the cited parameters it extracted, and ships a validation harness that tests those predictions.

## Focus Areas

- Planarian bioelectricity and regeneration
- EEG cognitive patterns and brain oscillations
- Ion channel dynamics and electrophysiology
- Bioelectric morphogenesis and pattern formation
- Memory mechanisms in regenerating tissue
- Bioelectric computing

## Data Sources

| Source | Kind | What it adds |
|---|---|---|
| PubMed / PMC | Literature | Peer-reviewed papers, full text where PMC has it |
| bioRxiv / medRxiv | Literature | Preprints, not yet peer reviewed |
| arXiv (q-bio) | Literature | Quantitative biology / biophysics preprints |
| PhysioNet | Datasets | Published EEG/ECG and related signal datasets |
| [UniProtKB](https://www.uniprot.org) | Protein | Curated function, sequence, cross-species orthologs for innexins, connexins, ion channels |
| [RCSB PDB](https://www.rcsb.org) | Structure | Experimentally solved 3D structures (method, resolution) |
| [AlphaFold DB](https://alphafold.ebi.ac.uk) | Structure | Free DeepMind/EMBL-EBI predicted structures + per-model confidence (pLDDT), for proteins without a solved structure |
| [NCBI Gene](https://www.ncbi.nlm.nih.gov/gene) | Genomic | Chromosome location, RefSeq accessions, curated gene summaries |
| SubtiWiki | Curated wiki | *B. subtilis* gene function, protein interactions, regulon/transcription-factor relationships |
| PlanMine (InterMine) | Curated DB | *S. mediterranea* gene, homology, RNAi expression and protein-domain annotations. No phenotype, pathway, or regulon classes exist in this source (see `collectors/planmine.py`) |

The bio-database collectors are free and require no API key (an `NCBI_API_KEY` raises NCBI Gene's rate limit but isn't required). They follow the project's science-first rule: every fact indexed comes from the source API's own response, never invented, see `MANIFEST.md`.

## Quickstart

```bash
# 1. Install
pip install -e ".[dev]"

# 2. Configure
cp .env.example .env
# Edit .env with your API keys

# 3. Collect papers from all sources
acheron collect

# 4. Index into vector store
acheron index

# 5. Query (interactive mode)
acheron query -i

# 6. Or start the web UI
acheron serve
```

## CLI Commands

| Command | Description |
|---------|-------------|
| `acheron collect` | Harvest papers from PubMed, bioRxiv, arXiv, PhysioNet |
| `acheron index` | Build/update the vector store from collected papers |
| `acheron query "question"` | Ask a question (single shot) |
| `acheron query -i` | Interactive query mode |
| `acheron query -r "question"` | Retrieve passages without LLM generation |
| `acheron add paper.pdf` | Add a local PDF manually |
| `acheron stats` | Show collection statistics |
| `acheron simulate --model grn --organism <name> --perturbation <gene>` | Simulate a gene knockdown's downstream effect using cited parameters extracted from the Library (`pip install -e ".[simulation]"` first) |
| `acheron simulate --model prediction --organism <name> --perturbation <gene>` | MODE 6: the same GRN simulation plus a real BETSE bioelectric run, combined into one confidence-scored prediction with a fed-through wet-lab protocol (`pip install -e ".[simulation]"` first; runs real BETSE, takes ~1-2 minutes). Add `--log` to log it to the experiment ledger before a real test runs. |
| `acheron ledger --entry-id <id> --record-outcome "..." --result match\|mismatch` | Attach a real, manually-entered experimental result to a previously-logged prediction |
| `acheron report --accuracy` | Real predicted-vs-actual accuracy (overall %, by organism, by cited-vs-UNKNOWN confidence tier), only counts predictions logged before a real test and later resolved with a real outcome; never a backtested/literature-matched number |
| `acheron validate benchmark-template <file>` | Write a deliberately-invalid case file for a person to fill with real, cited published outcomes |
| `acheron validate benchmark <cases.json>` | Blind, temporally held-out retrospective benchmark of the GRN leg (labelled retrospective, never written to the ledger) |
| `acheron validate ghk --channel-class Na\|K [--null-control]` | Compare a real BETSE perturbation with the analytic Goldman-Hodgkin-Katz shift (~1-2 min per run) |
| `acheron validate sensitivity --organism <o> --perturbation <g>` | SALib Morris/Sobol sensitivity of the GRN leg to its engineering dials (`pip install -e ".[validation]"`) |
| `acheron validate gold-sample <file>` / `gold-score <files>` | Sample chunks for a human to label, then score extraction precision, recall, and Cohen's kappa |
| `acheron serve` | Start the web interface |

The web interface (`acheron serve`) has four tabs: **Query** (ask + Discover/Analyze modes), **Library** (browse/search all indexed records with a per-source breakdown), **Ledger** (past discovery/analysis runs), and **Data Sources** (what each collector is and how to pull more of it in).

## Collection Options

```bash
# Collect from specific source
acheron collect --source pubmed

# Custom search queries
acheron collect -t "voltage-gated potassium channels" -t "gap junction signaling"

# More results per query
acheron collect -n 100

# Also download PDFs
acheron collect --download-pdfs
```

### Bio-database collection

The structural/genomic sources take gene or protein-style queries rather
than natural-language phrases, and aren't part of `--source all` (which
stays literature-only) since they need different query semantics:

```bash
# Protein function + sequence data (UniProtKB)
acheron collect --source uniprot -t "innexin" -t "connexin gap junction"

# Experimentally solved structures (RCSB PDB)
acheron collect --source pdb -t "connexin gap junction channel"

# Genomic context, chromosome location, RefSeq, curated summary (NCBI Gene)
acheron collect --source ncbi_gene -t "KCNQ1" -t "GJA1"

# Predicted structures (AlphaFold DB), looked up by UniProt accession,
# so run --source uniprot first to discover accessions, then:
acheron collect --source alphafold -t "P17302,Q9Y6N1"

# Index everything (literature + bio-databases) into the vector store
acheron index
```

## Architecture

```
src/acheron/
├── cli.py                 # Click CLI interface
├── config.py              # Pydantic settings from .env
├── models.py              # Domain models (Paper, TextChunk, etc.)
├── collectors/
│   ├── base.py            # Base collector with HTTP + retry
│   ├── pubmed.py          # PubMed/PMC via NCBI E-Utilities
│   ├── biorxiv.py         # bioRxiv content API
│   ├── arxiv.py           # arXiv Atom feed API
│   ├── physionet.py       # PhysioNet dataset API
│   ├── uniprot.py         # UniProtKB protein function/sequence data
│   ├── structures.py      # RCSB PDB + AlphaFold DB structure data
│   ├── ncbi_gene.py       # NCBI Gene genomic context
│   ├── subtiwiki.py       # SubtiWiki (B. subtilis)
│   └── planmine.py        # PlanMine (S. mediterranea)
├── extraction/
│   ├── pdf_parser.py      # PDF → structured text (PyMuPDF + pdfplumber)
│   ├── chunker.py         # Text → overlapping chunks
│   └── parameter_extractor.py  # Chunks → cited (subject)-[relationship]->(object) records
├── vectorstore/
│   └── store.py           # ChromaDB vector store
├── rag/
│   ├── pipeline.py        # Retrieve → rerank → generate with citations
│   ├── hypothesis_engine.py  # Six modes, incl. MODE 6 prediction
│   └── ledger.py          # Experiment ledger + predicted-vs-actual tracking
├── simulation/
│   ├── grn_model.py       # Gene-regulatory-network knockdown (Antimony + libRoadRunner)
│   └── betse_model.py     # Bioelectric Vmem shift via real BETSE runs
├── validation/
│   ├── stats.py           # Wilson, bootstrap, Brier, kappa
│   ├── benchmark.py       # Retrospective blind benchmark (not the track record)
│   ├── ghk.py             # Goldman-Hodgkin-Katz physics check of BETSE
│   ├── sensitivity.py     # SALib sensitivity of GRN engineering dials
│   └── gold.py            # Human-labelled extraction gold set
└── web/
    ├── app.py             # FastAPI application
    └── templates/
        └── index.html     # Web UI
```

## Configuration

All settings via environment variables or `.env` (see `.env.example`):

| Variable | Default | Description |
|----------|---------|-------------|
| `ACHERON_LLM_PROVIDER` | `anthropic` | `anthropic` or `openai` (any OpenAI-compatible endpoint) |
| `ANTHROPIC_API_KEY` | (required for `anthropic`) | Anthropic API key |
| `ANTHROPIC_MODEL` | `claude-sonnet-5` | Model for generation (set in `config.py`, one place only) |
| `ACHERON_LLM_API_KEY` | (empty) | OpenAI-compatible API key, only when provider is `openai` |
| `ACHERON_LLM_BASE_URL` | (empty) | OpenAI-compatible endpoint, e.g. `http://localhost:11434/v1` for Ollama |
| `ACHERON_LLM_MODEL` | (empty) | Model name for the `openai` provider |
| `ACHERON_EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Local sentence-transformer model |
| `ACHERON_EMBEDDING_API_KEY` | (empty) | If set, uses OpenAI embeddings instead |
| `NCBI_API_KEY` | (empty) | Optional; increases PubMed/NCBI Gene rate limits |
| `ACHERON_DATA_DIR` | `./data` | Storage root (ledger, parameters, validation reports) |
| `ACHERON_HOST` | `127.0.0.1` | Web server host |
| `ACHERON_PORT` | `8000` | Web server port |

## Embedding Options

**Local (default):** Uses `sentence-transformers/all-MiniLM-L6-v2`, no API key needed, runs on CPU.

**API-based:** Set `ACHERON_EMBEDDING_API_KEY` and `ACHERON_EMBEDDING_MODEL` to use OpenAI's `text-embedding-3-small` or similar.

## LLM Options

- **Anthropic (default):** set `ANTHROPIC_API_KEY`.
- **OpenAI-compatible:** set `ACHERON_LLM_PROVIDER=openai`, then `ACHERON_LLM_API_KEY`, `ACHERON_LLM_BASE_URL`, `ACHERON_LLM_MODEL` (OpenAI, Ollama, vLLM, TGI).

## Development

```bash
pip install -e ".[dev]"
pip install -e ".[simulation,validation]"   # optional: GRN/BETSE simulation and sensitivity analysis
pytest
ruff check src/
```

## License

MIT
