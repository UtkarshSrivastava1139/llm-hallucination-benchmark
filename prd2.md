
# FRONTEND MIGRATION TASK — LLMTrust

## Migrate to FastAPI + Vanilla HTML/CSS/JavaScript Without Changing Core Project Functionality

### 1. YOUR ROLE

Act as a Senior Full-Stack Engineer and UI/UX Designer.

Your task is to completely migrate the existing frontend of the LLM Hallucination Benchmark / LLMTrust project to a modern web interface using:

- **Backend:** FastAPI
- **Frontend:** HTML5, CSS3, Vanilla JavaScript
- **Charts:** Plotly.js
- **Icons:** Lucide Icons
- **Templating:** Jinja2
- **Database:** Preserve the existing database and storage implementation.

This is a frontend architecture and presentation migration, NOT a project rewrite.

The existing application is functional and contains important AI/ML evaluation logic. Your highest priority is preserving every existing core feature while improving how users interact with the application.

---

# 2. ABSOLUTE NON-NEGOTIABLE REQUIREMENT

**DO NOT CHANGE THE CORE FUNCTIONALITY OF THE EXISTING PROJECT.**

Before making any modifications, audit the repository and identify:

- Existing frontend implementation.
- Backend architecture.
- Provider gateway.
- Model discovery and selection.
- Dataset loaders.
- Experiment execution engine.
- Evaluation metrics.
- Storage layer.
- Reporting functionality.
- Existing API integrations.
- Existing configuration and environment variables.

Preserve all working implementations.

The following functionality must remain unchanged in terms of behavior and research methodology:

1. LLM provider integration.
2. Model discovery and selection.
3. Free-model eligibility checks.
4. SimpleQA and TruthfulQA dataset integration.
5. Experiment configuration.
6. Experiment execution.
7. Experiment checkpointing and recovery.
8. Accuracy calculation.
9. Hallucination-rate calculation.
10. Consistency evaluation.
11. Prompt-sensitivity evaluation.
12. Abstention analysis.
13. Statistical analysis.
14. Token usage and latency tracking.
15. Claim-level evaluation, if implemented.
16. Evidence verification, if implemented.
17. Experiment history and persistence.
18. CSV and JSON exports.
19. Report generation.

Do not simplify, remove, replace, or approximate existing functionality to make the frontend migration easier.

Do not change metric formulas, evaluation thresholds, dataset definitions, experiment configurations, or research methodology as part of this task.

If the existing implementation has bugs, document them separately. Do not silently alter the research methodology while migrating the interface.

---

# 3. TARGET ARCHITECTURE

Implement the following architecture:

```text
                 USER
                   |
                   v
          HTML / CSS / JavaScript
                   |
                   v
              FASTAPI
                   |
          -------------------
          |        |        |
          v        v        v
       Provider  Experiment Evaluation
       Gateway    Engine     Engine
          |        |        |
          -------------------
                   |
                   v
             STORAGE LAYER
                   |
                   v
          DATABASE / RESULTS
```

The frontend must communicate with the backend through HTTP APIs.

Use Jinja2 for serving HTML pages where appropriate.

Use JavaScript `fetch()` for dynamic interactions and API communication.

The backend should reuse existing Python modules rather than duplicating their logic.

### Important architectural rule

FastAPI should be an interface and orchestration layer around the existing project.

Do not move all Python logic into FastAPI route handlers.

Keep business logic independent of the web framework.

If an existing framework or entry point is already handling some functionality, migrate it carefully and preserve backward compatibility where practical.

---

# 4. FRONTEND DESIGN DIRECTION

Build a professional, premium, research-oriented SaaS interface.

The product should feel like an actual AI research and evaluation platform, not a college project dashboard or a basic data visualization tool.

Product identity:

**LLMTrust — LLM Reliability & Hallucination Evaluation Platform**

Visual direction:

- Modern research workspace.
- Clean and sophisticated.
- Light theme as the default.
- Optional dark theme if straightforward.
- Strong typography hierarchy.
- Carefully designed spacing.
- Consistent cards and panels.
- Minimal visual clutter.
- Professional charts.
- Responsive layouts.
- Subtle hover and transition effects.
- Consistent iconography.

Avoid:

- Default Bootstrap-looking interfaces.
- Generic Streamlit-style layouts.
- Excessive gradients.
- Too many colors.
- Unnecessary animations.
- Overcrowded dashboards.
- Giant decorative elements.
- Inconsistent component styling.

### Design system

Establish reusable design tokens for:

- Primary and secondary colors.
- Backgrounds.
- Surface colors.
- Borders.
- Typography.
- Spacing.
- Border radius.
- Shadows.
- Status indicators.

Create reusable CSS components for:

- Sidebar.
- Top navigation.
- Page headers.
- KPI cards.
- Data tables.
- Charts.
- Filters.
- Dialogs.
- Dropdowns.
- Badges.
- Buttons.
- Empty states.
- Loading states.
- Error states.

Do not duplicate styles across pages unnecessarily.


# 4A. DESIGN QUALITY, PRODUCT AUTHENTICITY & ANTI-AI-SLOP REQUIREMENTS

## Core design philosophy

I do not want a generic AI-generated dashboard, a template-looking SaaS interface, or an interface that merely looks impressive in screenshots.

I want a product that looks like it was thoughtfully designed and engineered by a professional product design team.

The final application must feel like a real, usable, presentation-ready AI research and analytics product.

**Design for actual usability first, visual appeal second, and decoration last.**

The product should communicate clarity, trust, precision, and technical sophistication.

## 1. Strictly avoid generic AI-generated design patterns

Do NOT produce:

- Generic AI SaaS dashboard templates.
- Excessive purple, blue, or pink gradients.
- Random gradient backgrounds.
- Glowing borders and neon effects.
- Excessive glassmorphism.
- Floating decorative shapes.
- Unnecessary abstract AI illustrations.
- Oversized headings that waste screen space.
- Randomly scattered cards.
- Excessive rounded containers.
- Decorative charts without meaningful data.
- Repetitive card layouts on every page.
- Fake activity feeds.
- Fake metrics or placeholder statistics presented as real.
- Unnecessary animations.
- Decorative AI-themed icons everywhere.

Do not use emojis anywhere in the product interface.

Use consistent, professional icons from Lucide or a similar icon library.

## 2. Information architecture and visual hierarchy

The interface must be easy to understand without requiring users to read every element.

Every page should have:

- One clear primary purpose.
- A meaningful page title.
- A concise description where necessary.
- Clearly organized content sections.
- A logical visual hierarchy.
- Appropriate spacing.
- Consistent alignment.
- Obvious primary and secondary actions.

Avoid overwhelming users with too many metrics, tables, charts, labels, and explanatory paragraphs on a single screen.

Do not try to display every available piece of information at once.

Use progressive disclosure:

- Show essential information first.
- Put secondary details behind expandable sections, tabs, dialogs, or detail views.
- Allow users to drill down into individual experiments and responses.
- Keep advanced configurations separate from ordinary workflows.

A user should be able to understand the purpose of a page within a few seconds.

## 3. Real product, not a collection of dashboard cards

Do not build the entire application as a grid of KPI cards.

Use different layouts according to the purpose of each page.

Examples:

- Overview: A concise summary with a few important metrics and recent experiments.
- Experiments: A structured data table with useful filters and clear status indicators.
- Model Comparison: A focused comparison workspace with carefully selected visualizations.
- Response Explorer: A readable inspection interface with clear separation between reference answers, model outputs, and evaluation results.
- Datasets: A clean registry or directory.
- Reports: A document-oriented listing with useful metadata and actions.
- Settings: A straightforward configuration interface.

Each page should have its own appropriate information architecture while maintaining a consistent design system.

## 4. Typography and spacing

Typography must be professional, readable, and consistent.

Use a restrained type scale.

Avoid:

- Excessively large headings.
- Too many font sizes.
- Decorative fonts.
- Dense paragraphs.
- Inconsistent text weights.

Maintain consistent spacing between:

- Page sections.
- Cards.
- Tables.
- Form fields.
- Labels.
- Buttons.
- Chart containers.

Use whitespace intentionally to improve comprehension.

Do not fill empty space with decorative content merely to make the interface appear busy.

## 5. Data visualization quality

Charts are an important part of this research platform, but they must communicate information rather than decorate the interface.

Requirements:

- Use the correct chart type for the data.
- Use consistent colors for the same model across visualizations.
- Label axes clearly.
- Show units and percentages.
- Include meaningful tooltips.
- Avoid unnecessary chart borders and backgrounds.
- Avoid excessive legends.
- Handle missing data properly.
- Make comparisons easy to interpret.
- Include sample sizes where relevant.
- Make chart titles descriptive.

Do not put five unrelated charts together just because space is available.

Every visualization must answer a specific analytical question.

Use Plotly.js professionally, with a consistent visual theme.

## 6. Color system

Use a restrained, intentional color palette.

The default interface should be light, with neutral backgrounds and carefully selected accent colors.

Use colors semantically:

- Green for successful or positive states.
- Red for errors or negative findings.
- Amber for warnings or uncertain states.
- Neutral tones for ordinary information.

Do not assign random colors to different cards or elements.

Model colors should remain consistent across all charts and comparison pages.

Color must never be the only way of communicating status.

## 7. Tables and data-heavy interfaces

Tables must be designed for real research workflows.

Requirements:

- Readable column widths.
- Proper alignment.
- Clear headers.
- Consistent row heights.
- Subtle separators.
- Useful sorting.
- Search and filtering where appropriate.
- Pagination for large datasets.
- Clear status indicators.
- Appropriate handling of long text.

Avoid showing enormous raw JSON objects directly in the main interface.

Use structured detail views, expandable sections, or formatted metadata panels.

## 8. Forms and interactions

All controls must have an obvious purpose.

Requirements:

- Clear labels.
- Helpful validation.
- Logical grouping.
- Meaningful defaults.
- Clear primary actions.
- Confirmation for destructive operations.
- Useful loading states.
- Clear success and error feedback.

Do not use decorative or non-functional buttons.

Do not create controls that look interactive but have no implementation.

Avoid unnecessary confirmation dialogs for ordinary actions.

## 9. Consistency across the application

Create and enforce a coherent design system.

Maintain consistency in:

- Sidebar dimensions.
- Navigation.
- Page headers.
- Typography.
- Buttons.
- Input fields.
- Tables.
- Cards.
- Charts.
- Status badges.
- Dialogs.
- Loading indicators.
- Empty states.

Components should feel like parts of the same product.

Avoid designing each page independently with unrelated visual styles.

## 10. Product authenticity and presentation readiness

The application must look credible during:

- Academic project demonstrations.
- Faculty presentations.
- Technical evaluations.
- Portfolio demonstrations.
- Screen recordings.
- Live product walkthroughs.

Prioritize:

- A polished first impression.
- Clear navigation.
- Realistic information density.
- Meaningful data presentation.
- Consistent interactions.
- Functional workflows.
- Clean responsive layouts.

Do not optimize exclusively for screenshots at the expense of usability.

Every displayed metric must come from actual stored or calculated data.

If no data exists, provide a thoughtfully designed empty state rather than fabricated values.

## 11. Reference-driven design process

Before implementing the UI:

1. Study professionally designed research platforms, analytics applications, and developer tools.
2. Identify useful patterns in navigation, tables, filters, charts, and data exploration.
3. Establish a visual direction for LLMTrust.
4. Create a coherent design system.
5. Apply it consistently across the application.

Use references for design inspiration, not for blindly copying another product.

Do not default to a generic dashboard template.

## 12. Final design acceptance test

Before declaring the frontend complete, review every page as a product designer.

Ask:

- Does this look like a real software product?
- Is the purpose of this page immediately clear?
- Is anything visually unnecessary?
- Is the page overcrowded?
- Are there too many cards?
- Are charts actually useful?
- Are the tables readable?
- Is the typography consistent?
- Are there any emojis or generic AI decorations?
- Do all controls work?
- Does the interface remain usable with real, large datasets?
- Would I confidently present this interface to faculty or demonstrate it in a technical portfolio?

If the answer to these questions is not satisfactory, refine the interface before declaring it complete.

**Final design principle: Build a credible, restrained, sophisticated research product—not an AI-generated dashboard aesthetic.**

---

# 5. APPLICATION NAVIGATION

Create a consistent application shell with a sidebar and top navigation.

Recommended navigation:

### 1. Overview

Main dashboard displaying:

- Total experiments.
- Total questions evaluated.
- Models evaluated.
- Overall accuracy.
- Overall hallucination rate.
- Average consistency.
- Average prompt sensitivity.
- Average latency.
- Recent experiments.
- Model performance overview.
- Recent system activity, if supported by existing data.

All displayed statistics must come from actual backend data.

Do not use hardcoded sample values.

### 2. Experiments

Allow users to:

- Browse previous experiments.
- View experiment details.
- Create a new experiment.
- Configure models.
- Select datasets.
- Set sample size.
- Configure repetitions.
- Set generation parameters.
- Start experiments.
- Monitor experiment progress.
- Resume supported experiments.
- Inspect failures.

Preserve every existing experiment configuration option.

### 3. Models

Display:

- Available providers.
- Discovered models.
- Selected benchmark models.
- Model family.
- Model identifier.
- Free-tier eligibility.
- API availability.
- Context information, where available.
- Model status.
- Last tested timestamp.

Provide appropriate filters.

Do not claim a model is free or available unless the backend has verified that information.

### 4. Model Comparison

Provide a professional comparison workspace.

Compare:

- Accuracy.
- Hallucination rate.
- Consistency.
- Prompt sensitivity.
- Abstention.
- Latency.
- Token usage.
- Cost, where available.

Use interactive Plotly.js visualizations.

Allow users to select models and experiments dynamically.

### 5. Datasets

Display:

- Available datasets.
- Dataset descriptions.
- Number of records.
- Categories.
- Dataset source.
- Dataset status.
- Dataset metadata.

Support existing dataset-selection functionality.

Do not alter source datasets.

### 6. Response Explorer

This is an important feature.

Allow users to inspect individual model responses.

Display:

- Original question.
- Reference answer.
- Generated answer.
- Model and provider.
- Prompt variant.
- Correctness classification.
- Hallucination classification.
- Latency.
- Token usage.
- Finish reason.
- Evaluation metadata.

Allow filtering and searching.

Where supported, compare responses from multiple models side by side.

### 7. Hallucination Analysis

Provide deeper analysis of hallucination patterns.

Display:

- Hallucination rates.
- Incorrect responses.
- Unsupported responses.
- Contradictory responses.
- Claim-level findings, if implemented.
- Evidence verification, if implemented.
- Model-wise comparison.
- Dataset-wise comparison.

Clearly distinguish response-level and claim-level metrics.

### 8. Reports

Provide access to:

- Experiment summaries.
- Model comparison reports.
- Evaluation reports.
- CSV exports.
- JSON exports.
- Existing report formats.

Preserve existing report generation logic.

### 9. Settings

Provide configuration interfaces for:

- Provider settings.
- Model preferences.
- Experiment defaults.
- Application preferences.
- Theme preferences.

Never expose API keys in frontend responses or browser JavaScript.

---

# 6. BACKEND IMPLEMENTATION

Use FastAPI to expose the existing project functionality.

Create clean, modular API routes.

Suggested organization:

```text
web/
├── app.py
│
├── routes/
│   ├── dashboard.py
│   ├── experiments.py
│   ├── models.py
│   ├── datasets.py
│   ├── responses.py
│   ├── analytics.py
│   └── reports.py
│
├── services/
│   ├── dashboard_service.py
│   ├── experiment_service.py
│   └── analytics_service.py
│
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── experiments.html
│   ├── models.html
│   ├── comparison.html
│   ├── datasets.html
│   ├── responses.html
│   ├── hallucinations.html
│   ├── reports.html
│   └── settings.html
│
└── static/
    ├── css/
    │   ├── main.css
    │   ├── components.css
    │   └── pages.css
    │
    ├── js/
    │   ├── app.js
    │   ├── dashboard.js
    │   ├── experiments.js
    │   ├── models.js
    │   ├── comparison.js
    │   ├── responses.js
    │   └── charts.js
    │
    └── assets/
```

Adapt this structure to the current repository rather than duplicating existing modules.

### API requirements

Provide appropriate endpoints for:

- Dashboard statistics.
- Experiment listing.
- Experiment creation.
- Experiment execution.
- Experiment progress.
- Experiment details.
- Model discovery.
- Model eligibility.
- Dataset listing.
- Response retrieval.
- Model comparison.
- Analytics.
- Report downloads.

Use appropriate HTTP methods and status codes.

Validate incoming request data.

Return consistent JSON response structures.

Implement error handling.

Do not expose internal exceptions, credentials, or sensitive configuration.

---

# 7. LONG-RUNNING EXPERIMENT EXECUTION

LLM experiments involve multiple API requests and can take several minutes.

Do not execute long-running experiments synchronously inside a browser request.

Implement a suitable background execution mechanism.

For the current local application, use the simplest reliable approach compatible with the existing architecture:

- A background task or worker.
- Persistent experiment status.
- Progress tracking.
- Error tracking.
- Checkpoint preservation.
- Resume support, where already implemented.

The frontend should:

1. Submit an experiment configuration.
2. Receive an experiment ID.
3. Display the experiment as running.
4. Fetch progress periodically or receive updates.
5. Display completed questions and failures where available.
6. Show final results when finished.

Use polling initially if that is sufficient.

WebSockets are optional, not mandatory.

Do not introduce Redis, Celery, or additional infrastructure unless genuinely required.

Prevent duplicate experiment execution.

---

# 8. CHARTS AND DATA VISUALIZATION

Use Plotly.js.

Build reusable chart components.

Required visualizations:

- Accuracy comparison.
- Hallucination-rate comparison.
- Consistency comparison.
- Prompt-sensitivity comparison.
- Latency comparison.
- Token usage comparison.
- Model performance overview.
- Dataset-wise analysis.
- Experiment history trends, where sufficient historical data exists.

Charts should:

- Use actual backend data.
- Have readable labels.
- Include tooltips.
- Support responsive layouts.
- Use consistent visual styling.
- Clearly display units and percentages.
- Handle empty datasets.
- Avoid misleading axes.

Do not generate fake charts with hardcoded data.

---

# 9. PERFORMANCE AND UX REQUIREMENTS

- Responsive desktop-first design.
- Mobile compatibility.
- Fast initial page loading.
- Lazy-load large result tables where appropriate.
- Avoid fetching unnecessary raw responses.
- Implement pagination.
- Use debounced search.
- Preserve filters where practical.
- Provide loading skeletons.
- Provide meaningful empty states.
- Provide useful error messages.
- Avoid full-page reloads for ordinary interactions.
- Prevent accidental duplicate submissions.

---

# 10. SECURITY

- Preserve `.env` configuration.
- Keep all API keys server-side.
- Never return secrets through APIs.
- Validate API inputs.
- Sanitize user-provided display content.
- Protect file download endpoints.
- Avoid exposing unrestricted filesystem access.
- Preserve `.gitignore`.
- Do not commit secrets or generated private data.

---

# 11. TESTING AND VALIDATION

The migration must be tested thoroughly.

### Backend tests

Verify:

- FastAPI starts successfully.
- Existing provider gateway works.
- Model discovery works.
- Dataset loaders work.
- Experiment creation works.
- Experiment execution works.
- Evaluation metrics remain unchanged.
- Storage works.
- Existing exports work.

### API tests

Verify:

- Dashboard endpoints.
- Model endpoints.
- Dataset endpoints.
- Experiment endpoints.
- Progress endpoints.
- Response endpoints.
- Analytics endpoints.
- Export endpoints.

### Frontend tests

Verify:

- Navigation.
- Dashboard loading.
- Experiment creation.
- Experiment monitoring.
- Model comparison.
- Dataset selection.
- Response inspection.
- Search and filtering.
- Charts.
- Export actions.
- Responsive layout.
- Error and empty states.

### Regression testing

This is mandatory.

Compare the behavior of the original application with the migrated application.

Use the same:

- Dataset.
- Questions.
- Model IDs.
- Prompts.
- Generation parameters.
- Evaluation rules.

Verify that the same stored responses produce the same evaluation results.

The migration must not change metric outputs.

If any differences occur, investigate and explain them.

---

# 12. MIGRATION STRATEGY

Perform the migration incrementally.

### Phase 1 — Audit

- Inspect existing frontend.
- Inspect backend.
- Identify existing application entry points.
- Map every current feature to the new UI.
- Document potential compatibility issues.

Create:

`docs/FRONTEND_MIGRATION_AUDIT.md`

### Phase 2 — FastAPI foundation

- Add FastAPI.
- Add Jinja2.
- Establish application entry point.
- Connect existing Python services.
- Implement initial API routes.
- Verify backend functionality.

### Phase 3 — Design system

- Establish CSS variables.
- Build sidebar.
- Build navigation.
- Build page layouts.
- Build reusable components.

### Phase 4 — Feature migration

Migrate all existing frontend features.

Do not skip functionality because it is inconvenient to implement.

### Phase 5 — Charts and analytics

Integrate Plotly.js and connect charts to real backend data.

### Phase 6 — Integration

Connect every frontend interaction to its actual backend functionality.

### Phase 7 — Testing

Run unit, API, frontend and regression tests.

Fix all critical issues.

### Phase 8 — Documentation and handover

Update:

- README.md.
- requirements.txt.
- Setup instructions.
- Run instructions.
- Architecture documentation.
- API documentation.

Provide a clear development startup command.

---

# 13. RESTRICTIONS

Do not:

- Rewrite the evaluation engine.
- Replace existing metric implementations.
- Change benchmark methodology.
- Remove provider integrations.
- Remove datasets.
- Change model eligibility logic.
- Replace existing storage unnecessarily.
- Delete experiment history.
- Delete existing results.
- Fabricate dashboard data.
- Introduce paid services.
- Add unnecessary frameworks.
- Add React or Next.js for this migration.
- Introduce Streamlit as the new frontend.
- Build a completely separate application disconnected from the existing Python project.

The desired result is one integrated application.

---

# 14. ACCEPTANCE CRITERIA

The migration is successful when:

1. The application starts through FastAPI.
2. The entire frontend is served through the new web application.
3. All existing core features remain accessible.
4. All pages use the new consistent design system.
5. The dashboard displays actual experiment data.
6. Model comparisons work.
7. Experiment creation and execution work.
8. Long-running experiment progress is visible.
9. Response inspection works.
10. Charts are interactive and data-driven.
11. Reports and exports remain functional.
12. Existing results remain intact.
13. Existing evaluation outputs remain unchanged for identical inputs.
14. The application is documented and reproducible.
15. No critical regression remains.

---

# 15. FINAL EXECUTION INSTRUCTION

Start by auditing the current repository.

Do not immediately modify or delete files.

First understand the current implementation and prepare a migration map.

Then implement the migration incrementally.

After each milestone:

- Explain what changed.
- List modified and created files.
- Run relevant tests.
- Report failures.
- Update migration documentation.

Do not stop after creating a plan or generating a frontend mockup.

Implement a fully integrated, functional application.

**The final objective is to transform the existing LLMTrust project into a polished, professional web-based research platform using FastAPI + HTML + CSS + Vanilla JavaScript + Plotly.js, while preserving 100% of the existing core evaluation functionality and research methodology.**
