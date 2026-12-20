# Eduardo Peiter Software Development Portfolio

[English](#english) | [Português](#português)

<a name="english"></a>
## English

This repository is my software development portfolio. It contains a curated set of production oriented projects across AI systems, MLOps, data engineering, and enterprise backends.

### Professional Experience Summary

**AI/LLM Engineer & Full Stack Developer** (2024)
- Delivered 4 production-ready AI/LLM integration projects for enterprise clients
- Specialized in AWS Bedrock, multi-provider LLM gateways, and cost optimization (60%+ reductions)
- Contract work for logistics companies, legal tech startups, and SaaS platforms
- Average project duration: 2-4 months with measurable business impact

**Enterprise Software Developer** (2023-2024)
- Developed logistics and warehouse management systems serving 120+ vehicles and 5+ enterprise clients
- Replaced legacy systems reducing operational overhead by 40%
- Specialized in ASP.NET Core, Clean Architecture, and multi-tenant SaaS platforms
- Deployed solutions handling 50+ daily active users with 99.5%+ uptime

**Data Engineering & MLOps Specialist** (2023-2024)
- Built production data pipelines processing 100K+ events/second with sub-second latency
- Implemented MLOps platforms with automated deployment, monitoring, and cost tracking
- Expertise in GCP, AWS, Kafka, Flink, Databricks, and ML model lifecycle management

### Featured projects

1. LedgerFlow: AI Document Intake for ERP Modernization `LedgerFlow`
   * React + TypeScript review workbench with an in-house component library, FastAPI + PostgreSQL (RLS, transactional outbox), Go worker extracting NF-e / invoice fields via rules and LLM structured output
2. Azure AI Multi Agent RAG Platform `Azure-AI-Multi-Agent-RAG-Platform`
   * Azure OpenAI, Azure AI Search, agentic orchestration, telemetry, evaluation design
3. NestJS AI Gateway and Next.js Dashboard `NestJS-AI-Gateway-Dashboard`
   * TypeScript first gateway, provider abstraction, SDK, UI surface
4. Databricks MLOps with MLflow and Responsible AI `Databricks-MLflow-Responsible-AI`
   * Lakehouse workflow, MLflow patterns, bias testing, explainability documentation
5. MCP Brazilian Tax Server `MCP-Brazilian-Tax-Server`
   * Model Context Protocol server (official Python SDK) exposing tools, resources and prompts for CNPJ/CPF validation, NF-e access key and XML parsing, consistency audit, tax calculation and CBS/IBS reform simulation; stdio and streamable HTTP with bearer auth
6. LangGraph AP Reconciliation Agent `LangGraph-AP-Reconciliation-Agent`
   * Stateful LangGraph agent for three-way invoice matching: durable SQLite checkpoints, human-in-the-loop interrupts, idempotent side effects, Langfuse tracing, and a golden-set evaluation that scores decisions and trajectories and gates CI
7. Tray.ai Workflow Patterns `Tray-Workflow-Patterns`
   * Nine importable Tray.ai workflows run end to end in a live workspace: LLM extraction with deterministic validation, source grounding and bounded self-repair, uncertain-write reconciliation, durable queue with idempotent finalize, shared HTTP hop with bounded retry, and offline evaluation
8. Gold Trading RL Research `Gold-Trading-RL-Research`
   * Recurrent multi-head PPO for intraday gold with a rule-based teacher, a custom simulation environment and a sealed out-of-sample protocol; reports the held-out results honestly, including what did not work
9. PT-BR GPT From Scratch `PTBR-GPT-From-Scratch`
   * GPT-style Transformer trained from scratch in PyTorch on Portuguese Wikipedia: custom BPE tokenizer (36% fewer tokens than GPT-2), RoPE/RMSNorm/SwiGLU model, DDP and FSDP2 training with exact resume, a 5-size scaling-law study, and LoRA fine-tuning of Qwen2.5-0.5B with Hugging Face for JSON extraction (88% exact records vs 20% few-shot)
10. Freight Ops Agent on Google Cloud `GCP-ADK-Freight-Ops-Agent`
   * Multi-agent assistant built with Google ADK and Gemini 3.5 Flash on Cloud Run: structured extraction, deterministic pricing from BigQuery lane history, human approval via ADK tool confirmation, idempotent quotes, Model Armor guardrails, A2A endpoint, OpenTelemetry traces in Cloud Trace, BigQuery agent analytics, and Terraform; a 30-case live evaluation on the deployed service (100% extraction and grounding, 0/5 injections produced a quote)
11. Event-Driven Document Extraction on Google Cloud `GCP-Gemini-Document-Pipeline`
   * Cloud Storage → Pub/Sub push (OIDC) → Cloud Run → Gemini PDF extraction with response schemas → validated rows in BigQuery: exactly-once writes keyed by object generation, retries with a dead-letter queue, replay and backfill tools, a quality view and cost per document; 90 synthetic PDFs across 3 layouts extracted with 100% field accuracy, plus a documented real incident and its recovery

### Enterprise tax and SAP focused projects

1. Brazilian Tax Calculation Library `.NET` `BrazilianTaxLibrary`
2. Brazilian Tax Reform System `BrazilianTaxReform-System`
3. SPED and NF-e Integration Hub `SPED-NFe-Integration-Hub`
4. RITA inspired Tax Enablement Platform `RITA-TaxEnablement-Platform`
5. SAP style ERP with tax modules `SAP-ERP-TaxModules`

### Elixir and Phoenix projects

1. Real Time Analytics with GraphQL Subscriptions `Elixir-GraphQL-Analytics`
   * Absinthe GraphQL, Phoenix PubSub, Dataloader batching, subscription debouncing
2. Phoenix Channels Chat Application `Elixir-Phoenix-Chat`
   * Phoenix Presence, GenServer room supervision, React frontend with custom hooks
3. E-Commerce Marketplace with GraphQL `Elixir-Phoenix-Marketplace`
   * Multi-context Absinthe schema, Ecto multi-tenancy patterns, React with Apollo Client

### Selected AI, data, and platform projects

* Multi LLM gateway with cost tracking `multi-llm-gateway`
* MLOps platform with MLflow and Kubernetes `MLOps-Platform-MLflow`
* Legal document analyzer with AWS Bedrock `legal-doc-analyzer-bedrock`
* Real time analytics pipeline `Real-Time-Analytics-Pipeline`
* GCP data engineering platform `GCP-DataEngineering-Platform`

### Notes

Some projects are proprietary and include documentation only. Full source code can be shared on request for non proprietary projects.

### Contact

* GitHub: https://github.com/Dudomon
* Location: Brazil
* Languages: Portuguese native, English professional

<a name="português"></a>
## Português

Este repositório é o meu portfólio de desenvolvimento. Ele contém um conjunto curado de projetos com foco em qualidade de produção nas áreas de sistemas de IA, MLOps, engenharia de dados e backends empresariais.

### Resumo da Experiência Profissional

**Engenheiro de IA/LLM & Desenvolvedor Full Stack** (2024)
- Entregues 4 projetos de integração de IA/LLM prontos para produção para clientes empresariais
- Especializado em AWS Bedrock, gateways multi-LLM e otimização de custos (reduções de 60%+)
- Trabalho por contrato para empresas de logística, startups de legal tech e plataformas SaaS
- Duração média dos projetos: 2-4 meses com impacto mensurável nos negócios

**Desenvolvedor de Software Empresarial** (2023-2024)
- Desenvolvi sistemas de gestão de logística e armazéns atendendo 120+ veículos e 5+ clientes empresariais
- Substituí sistemas legados reduzindo overhead operacional em 40%
- Especializado em ASP.NET Core, Clean Architecture e plataformas SaaS multi-tenant
- Soluções deployadas com 50+ usuários ativos diários e 99.5%+ uptime

**Especialista em Engenharia de Dados & MLOps** (2023-2024)
- Construí pipelines de dados em produção processando 100K+ eventos/segundo com latência sub-segundo
- Implementei plataformas MLOps com deployment automatizado, monitoramento e rastreamento de custos
- Expertise em GCP, AWS, Kafka, Flink, Databricks e gerenciamento do ciclo de vida de modelos ML

### Projetos em destaque

1. LedgerFlow: Captura de Documentos com IA para Modernização de ERP `LedgerFlow`
   * Workbench de revisão em React + TypeScript com biblioteca de componentes própria, FastAPI + PostgreSQL (RLS, transactional outbox), worker em Go extraindo campos de NF-e / faturas com regras e LLM com saída estruturada
2. Plataforma RAG Multi Agent com Azure `Azure-AI-Multi-Agent-RAG-Platform`
   * Azure OpenAI, Azure AI Search, orquestração com agentes, telemetria, desenho de avaliação
3. Gateway de IA com NestJS e Dashboard com Next.js `NestJS-AI-Gateway-Dashboard`
   * Gateway TypeScript, abstração de provedores, SDK, superfície de UI
4. MLOps com Databricks, MLflow e Responsible AI `Databricks-MLflow-Responsible-AI`
   * Lakehouse, padrões de MLflow, testes de viés, documentação de explicabilidade
5. Servidor MCP Fiscal Brasileiro `MCP-Brazilian-Tax-Server`
   * Servidor Model Context Protocol (SDK oficial em Python) com tools, resources e prompts para validação de CNPJ/CPF, chave de acesso e XML de NF-e, auditoria de consistência, cálculo de tributos e simulação da reforma CBS/IBS; stdio e streamable HTTP com autenticação bearer
6. Agente de Conciliação de Contas a Pagar com LangGraph `LangGraph-AP-Reconciliation-Agent`
   * Agente LangGraph com estado para three-way match de faturas: checkpoints duráveis em SQLite, interrupções para revisão humana, efeitos colaterais idempotentes, tracing com Langfuse e avaliação com golden set que mede decisões e trajetórias e bloqueia o CI
7. Padrões de Workflow no Tray.ai `Tray-Workflow-Patterns`
   * Nove workflows importáveis do Tray.ai executados de ponta a ponta num workspace real: extração com LLM e validação determinística, rastreabilidade à fonte e auto-reparo limitado, reconciliação de escrita incerta, fila durável com finalização idempotente, hop HTTP compartilhado com retry limitado e avaliação offline
8. Pesquisa de RL para Trading de Ouro `Gold-Trading-RL-Research`
   * PPO recorrente multi-head para ouro intraday, com professor baseado em regras, ambiente de simulação próprio e protocolo selado fora da amostra; resultados do holdout reportados com honestidade, incluindo o que não funcionou
9. GPT em Português do Zero `PTBR-GPT-From-Scratch`
   * Transformer estilo GPT treinado do zero em PyTorch na Wikipédia em português: tokenizador BPE próprio (36% menos tokens que o GPT-2), modelo com RoPE/RMSNorm/SwiGLU, treino com DDP e FSDP2 e retomada exata, estudo de lei de escala com 5 tamanhos e fine-tuning com LoRA do Qwen2.5-0.5B no Hugging Face para extração de JSON (88% de registros exatos contra 20% com few-shot)
10. Agente de Operações de Frete no Google Cloud `GCP-ADK-Freight-Ops-Agent`
   * Assistente multiagente com Google ADK e Gemini 3.5 Flash no Cloud Run: extração estruturada, precificação determinística a partir do histórico de rotas no BigQuery, aprovação humana via confirmação de ferramenta do ADK, cotações idempotentes, guardrails com Model Armor, endpoint A2A, traces OpenTelemetry no Cloud Trace, analytics do agente no BigQuery e Terraform; avaliação ao vivo com 30 casos no serviço implantado (100% de extração e fundamentação, 0 de 5 injeções geraram cotação)
11. Extração de Documentos Orientada a Eventos no Google Cloud `GCP-Gemini-Document-Pipeline`
   * Cloud Storage → Pub/Sub push (OIDC) → Cloud Run → extração de PDF com Gemini e response schema → linhas validadas no BigQuery: gravação exatamente uma vez pela geração do objeto, retries com dead-letter queue, ferramentas de replay e backfill, view de qualidade e custo por documento; 90 PDFs sintéticos em 3 layouts extraídos com 100% de acerto por campo, além de um incidente real documentado com a recuperação

### Projetos empresariais de impostos e integração com SAP

1. Biblioteca de cálculo tributário `.NET` `BrazilianTaxLibrary`
2. Sistema de Reforma Tributária `BrazilianTaxReform-System`
3. Hub de integração SPED e NF-e `SPED-NFe-Integration-Hub`
4. Plataforma de Tax Enablement inspirada no RITA `RITA-TaxEnablement-Platform`
5. ERP estilo SAP com módulos fiscais `SAP-ERP-TaxModules`

### Projetos Elixir e Phoenix

1. Analytics em Tempo Real com GraphQL Subscriptions `Elixir-GraphQL-Analytics`
   * Absinthe GraphQL, Phoenix PubSub, Dataloader batching, debouncing de subscriptions
2. Aplicacao de Chat com Phoenix Channels `Elixir-Phoenix-Chat`
   * Phoenix Presence, supervisao de salas com GenServer, frontend React com hooks customizados
3. Marketplace E-Commerce com GraphQL `Elixir-Phoenix-Marketplace`
   * Schema Absinthe multi-contexto, patterns de multi-tenancy com Ecto, React com Apollo Client

### Projetos selecionados de IA, dados e plataforma

* Gateway multi LLM com rastreamento de custos `multi-llm-gateway`
* Plataforma MLOps com MLflow e Kubernetes `MLOps-Platform-MLflow`
* Analisador de documentos jurídicos com AWS Bedrock `legal-doc-analyzer-bedrock`
* Pipeline de analytics em tempo real `Real-Time-Analytics-Pipeline`
* Plataforma de engenharia de dados na GCP `GCP-DataEngineering-Platform`

### Observações

Alguns projetos são proprietários e mostram somente documentação. O código completo pode ser disponibilizado mediante solicitação para projetos não proprietários.

### Contato

* GitHub: https://github.com/Dudomon
* Localização: Brasil
* Idiomas: Português nativo, Inglês profissional

Last update: 2026-12-09
