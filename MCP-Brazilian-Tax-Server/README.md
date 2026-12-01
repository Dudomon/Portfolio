# MCP Brazilian Tax Server

A [Model Context Protocol](https://modelcontextprotocol.io) server that gives LLM agents
deterministic tools for Brazilian fiscal work: CNPJ/CPF validation (including the new
alphanumeric CNPJ), NF-e access key decoding, safe NF-e XML parsing, a totals consistency
audit, ICMS/IPI/PIS/COFINS item calculation and a CBS/IBS tax-reform transition simulation.
It exposes tools, resources and prompts over stdio and streamable HTTP, and is built on
the official `mcp` Python SDK (1.30).

> **Portfolio project.** This is a reference implementation, not deployed anywhere and not
> used by any customer. All tax rates come from a versioned file of **illustrative sample
> data** and are not authoritative legal rates. The NF-e samples are synthetic: invented
> companies, CNPJs generated from made-up roots with valid check digits, homologation
> environment, unsigned. Nothing here is tax advice. See
> [What is and is not verified](#what-is-and-is-not-verified) for exactly what was run.

## The problem

Brazilian fiscal documents are dense, strictly structured and unforgiving: an NF-e carries
dozens of values per item, check digits on every identifier and totals that must reconcile to
the cent. LLMs are good at explaining this domain and bad at the arithmetic inside it. Asked
to audit an invoice, a plain chat model will:

- "validate" a CNPJ by its shape and miss a wrong check digit;
- add up item taxes approximately and report a mismatch that does not exist (or miss one);
- quote an ICMS rate from memory with no source or date;
- happily read an XML with a `DOCTYPE`, which a careless tool would expand.

An MCP server fixes the split of responsibilities: the model plans, explains and talks to
the user; the server does the exact, testable work and says where every number came from.
The same tools then work in any MCP client (Claude Desktop, Claude Code, IDE agents, custom
agents) without re-implementing them per framework.

## Architecture

```mermaid
flowchart LR
    subgraph Clients
        CD[Desktop / IDE client<br/>stdio]
        AG[Remote agent<br/>streamable HTTP]
        EX[examples/stdio_client_demo.py]
    end

    subgraph Server["br-tax-mcp"]
        AUTH[Bearer token middleware<br/>HTTP only]
        MCP[FastMCP layer<br/>tools · resources · prompts<br/>error mapping · JSON logs]
        subgraph Domain["Domain (pure Python, no MCP imports)"]
            DOC[documents<br/>CNPJ / CPF]
            KEY[access_key]
            XML[nfe_xml<br/>defusedxml]
            CON[consistency]
            TAX[taxes<br/>item calc + reform]
            RT[rates]
        end
        DATA[(sample-rates.v2026.1.json<br/>ILLUSTRATIVE)]
        SMP[(synthetic NF-e samples)]
    end

    CD --> MCP
    EX --> MCP
    AG --> AUTH --> MCP
    MCP --> DOC & KEY & XML & CON & TAX
    CON --> XML & KEY & DOC
    TAX --> RT --> DATA
    MCP -. resources .-> DATA & SMP
```

| Path | Responsibility |
| --- | --- |
| `src/br_tax_mcp/domain/` | Pure fiscal logic: documents, access key, XML parsing, consistency, taxes, rate table, UFs |
| `src/br_tax_mcp/server.py` | MCP tools, resources and prompts; maps domain errors to tool errors; logs each call |
| `src/br_tax_mcp/auth.py` | ASGI bearer-token middleware for the HTTP transport |
| `src/br_tax_mcp/__main__.py` | CLI (`br-tax-mcp --transport stdio\|http`) |
| `src/br_tax_mcp/data/` | Versioned illustrative rate table and synthetic NF-e samples |
| `scripts/generate_samples.py` | Regenerates the samples with the project's own tax engine (`--check` in CI) |
| `examples/` | Scripted stdio client (no key) and an optional Claude tool-use loop (your key) |
| `tests/` | Unit tests plus tests through real MCP sessions: in-memory, stdio subprocess, HTTP |

## Tools

Every tool is read-only, idempotent and closed-world (annotated as such), takes typed
parameters (so the client gets a JSON Schema) and returns a typed model (so the client gets
an `outputSchema` and `structuredContent`). Money is serialized as decimal strings such as
`"4318.48"` to avoid float rounding.

| Tool | What it does |
| --- | --- |
| `validate_cnpj` | Check digits for numeric and **alphanumeric** CNPJ (IN RFB 2.229/2024). Invalid input is a normal result with `valid: false` and a `reason`, not an error. |
| `validate_cpf` | CPF check digits, same result shape. |
| `parse_nfe_access_key` | Decodes the 44-digit key into UF, AAMM, emitter CNPJ (or zero-padded CPF), model, series, number, emission type, cNF and DV; verifies the mod-11 DV and lists every problem in `issues`. |
| `parse_nfe_xml` | Parses an `<NFe>` or `<nfeProc>` (layout 4.00) into identification, emitter, recipient, items with ICMS/IPI/PIS/COFINS groups, and declared `ICMSTot` totals. |
| `check_nfe_consistency` | Recomputes `vProd = qCom × vUnCom`, each tax as base × rate, every `ICMSTot` field from the items and `vNF` (both from items and from the declared totals); cross-checks the access key against `ide` and validates emitter/recipient documents. Each finding has a code, XML location, declared and recomputed values. |
| `calculate_taxes` | ICMS, IPI, PIS and COFINS for one item of a B2B goods sale. Rates not passed are taken from the rate table (ICMS by origin/destination UF and goods origin, IPI by NCM, PIS/COFINS by regime), and each line says whether its rate came from `input` or `rate_table:<version>`. Returns its assumptions and the table disclaimer. |
| `simulate_tax_reform` | Projects ICMS, IPI, PIS, COFINS, CBS and IBS on one operation for each year 2026–2033 (test year offset, PIS/COFINS → CBS in 2027, ICMS stepped down 2029–2032, full IBS in 2033), with the change against today's burden and an explicit list of assumptions. |

## Resources and prompts

| Kind | URI / name | Content |
| --- | --- | --- |
| Resource | `brtax://rates/current` | The full rate table, including `version`, `status` and `disclaimer` |
| Resource | `brtax://ufs` | The 27 UFs with IBGE code (`cUF`), name and region |
| Template | `brtax://ufs/{abbreviation}` | One UF plus its illustrative internal ICMS rate |
| Template | `brtax://samples/nfe/{variant}` | Synthetic NF-e XML: `valid` or `inconsistent` (three planted errors) |
| Prompt | `audit_nfe(xml)` | Instructs the model to run the consistency check and parse, then report findings without guessing tax rules |
| Prompt | `reform_impact_briefing(value, origin_uf, destination_uf, regime)` | Instructs the model to run the simulation and brief a finance manager, stating that rates are sample data |

## Design decisions

- **Domain layer with no MCP imports.** `br_tax_mcp.domain` is plain Python and Pydantic.
  The MCP layer only declares parameters, calls a domain function and maps errors, so the
  fiscal logic is unit-tested without a server and could back a REST API or a batch job.
- **Typed in, typed out.** Tool parameters use `Annotated` types with bounds and patterns
  (`ge=0`, two-letter UF, NCM pattern, rates 0–100), so bad input is rejected by schema
  validation with a message naming the field. Return types are Pydantic models, so FastMCP
  publishes an `outputSchema` and the SDK validates every result against it.
- **"Invalid" is not an error.** An invalid CNPJ or an inconsistent NF-e is the answer to the
  question, returned as data. Tool errors (`isError: true`) are reserved for input the server
  cannot process, and their text says what to fix ("An access key has exactly 44 digits…").
  Unexpected exceptions return a generic message with a reference id that is logged with the
  traceback; internal details are not leaked to the model.
- **Decimal money, half-up to cents per tax**, the way values appear on the NF-e. The
  consistency check uses a configurable tolerance (default R$0.01).
- **Rates are data, versioned and labelled.** The bundled table is
  `sample-rates.v2026.1.json`, validated into a Pydantic model at startup. It carries a
  `status: ILLUSTRATIVE SAMPLE DATA - NOT AUTHORITATIVE` and a disclaimer that every
  calculation result repeats. A different table can be supplied with `RATE_TABLE_PATH`
  without code changes. The interstate ICMS structure (12% / 7% / 4%) follows the Senate
  resolutions; internal rates, IPI by NCM and the CBS/IBS reference rates are illustrative.
- **Assumptions travel with results.** Tax and reform results include an `assumptions` list
  (regular regime, no ST/FCP/DIFAL, ICMS excluded from the PIS/COFINS base per STF Tema 69,
  gross taxes without credits, constant price, and so on), so an agent can surface them.
- **Alphanumeric CNPJ, verified against the published example.** Each character is valued
  as its ASCII code minus 48 with the usual mod-11 weights; the implementation reproduces
  the Receita Federal example `12.ABC.345/01DE-35` and reduces exactly to the classic numeric
  algorithm. The **access key** parser still accepts digits only: alphanumeric CNPJs in the
  key (NT 2025.001) are not implemented because I could not confirm the DV rule for that case
  from a primary source.
- **Synthetic samples generated by the engine itself.** `scripts/generate_samples.py` builds
  the sample NF-e with `calculate_taxes`, so the valid sample is consistent by construction,
  and plants three known errors in the inconsistent one. A test and a CI step fail if the
  committed files drift from the generator.
- **Static bearer token instead of the SDK's OAuth hooks.** The SDK's `AuthSettings` +
  `TokenVerifier` path is built for an OAuth 2.1 resource server and publishes metadata
  pointing at an authorization server. A single shared token has no issuer, so advertising
  one would be misleading. A small pure-ASGI middleware (not `BaseHTTPMiddleware`, which
  would buffer the SSE streams) guards the MCP path. Moving to OAuth means passing a
  `TokenVerifier` and `AuthSettings` to `FastMCP` and deleting the middleware.
- **No framework beyond the SDK.** FastMCP's decorators already generate schemas and route
  requests; the server is one `build_server(settings)` factory, so tests build isolated
  instances with their own settings.

## Security notes

- **XML.** Parsed with `defusedxml` with `forbid_dtd`, `forbid_entities` and
  `forbid_external`: any `DOCTYPE` is rejected, which blocks XXE, entity-expansion
  ("billion laughs") and external DTD fetches. Tests cover all three. Size is checked before
  parsing (`MAX_XML_BYTES`, default 1 MB), item count is capped at the layout's 990, and the
  HTTP request body limit is set from the XML limit.
- **HTTP authentication.** HTTP mode refuses to start unless `MCP_AUTH_TOKEN` is set with at
  least 32 characters. Tokens are compared in constant time (`hmac.compare_digest`).
  Unauthenticated requests get `401` with `WWW-Authenticate: Bearer` and are logged without
  the token. `/healthz` is public and returns only version information.
- **DNS rebinding.** Bound to `127.0.0.1`, the SDK's Host/Origin validation is on. When bound
  elsewhere (e.g. `0.0.0.0` in a container), list accepted hosts in `MCP_ALLOWED_HOSTS` or
  rely on the gateway in front. Terminate TLS at a proxy; the server speaks plain HTTP.
- **No secrets in the repo.** Configuration comes from the environment or a local `.env`
  (git-ignored); `.env.example` documents every variable with empty secrets.
- **Taxpayer data in logs.** Logs are JSON lines on stderr (stdout is the stdio protocol
  channel). Tool arguments are never logged — NF-e documents contain names, addresses and
  tax IDs — only the tool name, outcome, duration and input size.
- **Container.** Multi-stage image, locked dependencies, non-root user (uid 10001), no build
  tools in the runtime stage.
- **Not addressed:** NF-e signature verification, rate limiting, per-client authorization and
  multi-tenant isolation. A real deployment would add a gateway and an identity provider.

## Running locally

Requirements: Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv run pytest

# Scripted end-to-end demo over stdio: lists tools/resources/prompts, audits the synthetic
# NF-e, recalculates taxes and simulates the reform. No API key needed.
uv run python examples/stdio_client_demo.py

# Run the server
uv run br-tax-mcp                                   # stdio (default)
export MCP_AUTH_TOKEN=$(python -c "import secrets; print(secrets.token_urlsafe(32))")
uv run br-tax-mcp --transport http --port 8000      # http://127.0.0.1:8000/mcp
curl -s localhost:8000/healthz
```

Optional: connect the server to Claude with your own credentials (spends tokens on your
account):

```bash
uv sync --group llm-example
export ANTHROPIC_API_KEY=...        # or `ant auth login`
uv run python examples/llm_agent.py "Audit the sample NF-e and tell me if it can be booked."
```

Container:

```bash
docker build -t br-tax-mcp .
docker run --rm -p 8000:8000 -e MCP_AUTH_TOKEN=$MCP_AUTH_TOKEN br-tax-mcp
```

## Registering it in an MCP client

**Claude Desktop** (`claude_desktop_config.json`), stdio:

```json
{
  "mcpServers": {
    "br-tax": {
      "command": "uv",
      "args": ["--directory", "/absolute/path/to/MCP-Brazilian-Tax-Server", "run", "br-tax-mcp"]
    }
  }
}
```

**Claude Code**, stdio or HTTP:

```bash
claude mcp add br-tax -- uv --directory /absolute/path/to/MCP-Brazilian-Tax-Server run br-tax-mcp
claude mcp add --transport http br-tax http://127.0.0.1:8000/mcp \
  --header "Authorization: Bearer $MCP_AUTH_TOKEN"
```

Any other client that supports stdio or streamable HTTP works the same way: command
`br-tax-mcp` (or `python -m br_tax_mcp`), or URL `http(s)://<host>/mcp` with an
`Authorization: Bearer` header.

## Continuous integration

`.ci/workflow.yml` is written to run from the monorepo root (path filter and
`working-directory: MCP-Brazilian-Tax-Server`). It runs Ruff, Ruff format check, strict
mypy, pytest, the sample-drift check and the stdio demo with the locked dependency set, and
in a second job builds the Docker image and smoke-tests `/healthz` and the `401` response.
No step needs credentials.

## What is and is not verified

Run on Windows 11, Python 3.12.13, uv 0.11.13, `mcp` 1.30.0:

| Check | Result |
| --- | --- |
| `uv run pytest` | **79 passed** (domain unit tests; MCP protocol tests through an in-memory `ClientSession`; a real stdio subprocess session; real streamable HTTP via uvicorn with 401 checks and an authenticated session) |
| `uv run ruff check .` and `uv run ruff format --check .` | Pass |
| `uv run mypy` (strict, `src`, `tests`, `examples`, `scripts`) | Pass, 29 files |
| `uv run python examples/stdio_client_demo.py` | Ran end to end: 7 tools, 2 resources, 2 templates, 2 prompts; valid sample consistent; inconsistent sample reports the 3 planted errors plus the `vNF` mismatch they cause; XXE refused |
| `uv run python scripts/generate_samples.py --check` | Pass (samples match the generator) |
| `br-tax-mcp --transport http` by hand | Started; `401` without token; `initialize` succeeded with token; `/healthz` returned; refused to start with a short token |

| GitHub Actions workflow (both jobs) | Passed on the first push: the Python job, and the Docker job that builds the image and smoke-tests `/healthz` and the `401` response |

**Not verified:**

- **Docker image locally** — Docker was not available on the development machine; the image
  has only been built and smoke-tested by the CI job above.
- **`examples/llm_agent.py`** has not been run (it needs an Anthropic API key and spends
  tokens). The `anthropic` package is not installed in the dev environment, so mypy treats
  it as untyped and its SDK calls are not verified either.
- **Client registration** snippets for Claude Desktop and Claude Code were not exercised.
- **Tax correctness.** The arithmetic is tested against hand-computed values, but rates,
  bases and the reform schedule are simplified, illustrative models; they were not checked
  against legislation or a tax professional. The synthetic XML follows the NF-e 4.00
  structure but was not validated against the official XSD.
