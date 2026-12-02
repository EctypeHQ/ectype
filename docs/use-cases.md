# What people use Ectype for

Ectype learns a statistical fingerprint of a table and generates new rows that behave like the
original without being the original. That is useful anywhere real data is needed but hard to
use: it is locked down, it holds personal details, there is not enough of it, or it does not
exist yet.

This page lists practical uses, first by the job to be done and then by industry. Everything
here uses features that exist today: single tables, time series, linked tables, drift
comparison, what-if scenarios and stand-ins for personal columns.

- [By the job to be done](#by-the-job-to-be-done)
- [By industry](#by-industry)
- [What Ectype is not for](#what-ectype-is-not-for)

## By the job to be done

### Build and test software
- **Realistic test databases.** Fill a development or staging database with rows that have the
  shapes, ranges, empty cells and odd cases of production, without copying production.
- **Load and performance tests.** Generate ten times or a thousand times your current volume to
  see where queries, pipelines and dashboards slow down.
- **Migration rehearsals.** Run a schema change or a platform move against lifelike data before
  touching the real thing.
- **Reproducible bug reports.** Share a table that triggers the problem instead of a customer's
  data.
- **Continuous integration.** Keep a small fingerprint file in the repository and generate
  fresh test data on every run. The same seed gives the same rows on one platform with the same
  versions and thread count; a hosted CI service can run each job on another machine, so check
  the generated data with the validator rather than by its bytes.

### Develop analytics and models
- **Prototype before access is granted.** Start building features, queries and dashboards while
  the request for the real data is still in review.
- **Share a working sample with a contractor or vendor** so they can build against the right
  structure.
- **Notebook and tutorial data.** Publish examples that run for everyone, on data that looks
  like the real problem.
- **Benchmark methods fairly.** Generate many independent datasets from the same fingerprint to
  see how stable a method is.

### Share data across a boundary
- **Between teams** that are not all cleared for the raw records.
- **With partners, auditors or regulators** who need to understand the data's structure.
- **With researchers and students,** as a companion to a paper or a course.
- **Across regions** where the raw records must stay where they are. The fingerprint is a small
  file of statistics, not rows.

### Watch for change
- **Drift detection.** Compare this month's fingerprint with last month's to see which columns
  and relationships moved, without storing or re-reading either month's rows.
- **Pipeline checks.** Fail a build when an upstream feed changes shape.
- **Vendor data acceptance.** Check a new delivery against the fingerprint of the last good one.

### Explore what could happen
- **What-if scenarios.** Shift an average, widen a spread, strengthen a relationship or mix two
  populations, then generate data for that world.
- **Stress cases.** Produce more of the rare situations a system must survive.
- **Planning for a launch.** Describe a table that does not exist yet from a specification and
  generate data for it, so work can start before the first real record arrives.

### Teach, demonstrate and sell
- **Product demos** with data that looks like the customer's industry.
- **Training environments** for new staff, with no risk of exposing a real customer.
- **Classroom datasets** with realistic mess: missing values, skew, coded categories.
- **Hackathons and competitions** on data that can be handed out freely.

## By industry

### Banking and payments
- Transaction tables for testing fraud rules and monitoring systems.
- Customer and account tables for building onboarding and servicing software.
- Loan applications for developing and explaining credit models before production access.
- Month-over-month drift checks on feeds from core systems.

### Insurance
- Policy and claims tables for pricing and reserving prototypes.
- Claims histories with realistic delays between events, for workflow testing.
- Shareable samples for reinsurers, brokers and actuarial consultants.

### Healthcare and life sciences
- Encounter, claims and billing tables for building and testing health IT systems.
- Lifelike tables for teaching clinical coding, analytics and epidemiology.
- Trial-style tables for designing analyses and checking pipelines before unblinding.
- Hospital operations data (admissions, bed use, waiting times) for capacity planning tools.

### Retail and e-commerce
- Orders, baskets and returns for testing recommendation, pricing and promotion systems.
- Store-by-day sales series for trying forecasting methods.
- Customer tables for building loyalty and segmentation tools without real customers.
- Supplier and inventory tables for testing replenishment logic at scale.

### Telecommunications
- Call and usage records for billing and rating tests.
- Subscriber tables for churn analysis prototypes.
- Network event streams for testing alerting and capacity tools.

### Manufacturing and industrial
- Sensor and machine logs for testing monitoring and maintenance software.
- Quality inspection tables for process-control dashboards.
- Production orders and bills of materials for planning-system tests.

### Energy and utilities
- Meter readings for billing, forecasting and demand-response prototypes.
- Outage and work-order tables for field-service software.
- Customer tables for tariff and affordability analysis.

### Logistics and transportation
- Shipments, routes and delivery events for testing tracking and planning systems.
- Fleet and maintenance records for scheduling tools.
- Trip and ridership tables for demand analysis.

### Government and public sector
- Permits, inspections, licences and service requests for building citizen-facing systems.
- Shareable versions of administrative tables for policy analysis and open-data previews.
- Benefit and case-management tables for testing eligibility rules.
- Procurement and spending tables for audit-tool development.

### Education and academic research
- Teaching datasets for statistics, data science and econometrics courses.
- Student-record tables for testing learning-management and reporting systems.
- Companion data for publications when the original cannot be released.
- Replication exercises: many datasets with the same known structure.

### Human resources and workforce
- Employee and payroll tables for testing HR and payroll software.
- Hiring pipelines for analytics prototypes.
- Workforce planning scenarios: change turnover or headcount mix and see the effect.

### Marketing, advertising and customer analytics
- Campaign and event tables for building attribution and reporting tools.
- Survey responses for testing analysis scripts before fieldwork ends.
- Customer journeys for demo dashboards.

### Software and SaaS
- Seed data for product demos, trials and sandboxes.
- Tenant-shaped test data for multi-customer platforms.
- Usage and billing tables for metering tests.

### Cybersecurity and IT operations
- Log and event tables for testing detection rules and dashboards.
- Asset and access inventories for training exercises.
- Incident tickets for tooling and reporting prototypes.

### Real estate and construction
- Listings, permits and inspections for market-analysis tools.
- Project cost and schedule tables for estimating software.
- Contractor and bid tables for procurement systems.

### Nonprofits and international development
- Beneficiary and programme tables for building case-management tools.
- Survey microdata for training analysts.
- Donor and grant tables for reporting systems.

## What Ectype is not for

- **It is not a legal or compliance determination.** Ectype reduces the risk that real records
  or real personal values appear in its output, and it measures that risk with attack tests.
  It does not certify that a dataset satisfies any regulation. That judgement belongs to you
  and your advisers.
- **It does not provide a formal privacy guarantee** such as differential privacy.
- **It works on tables.** Free text, images, audio and documents are out of scope. Text columns
  are left out of the output or replaced with stand-ins.
- **It reproduces patterns, not individuals.** Rare one-off cases are deliberately not
  reproduced, so it is the wrong tool for studying a specific outlier.
- **Check before you rely on it.** A model trained only on synthetic data should be tested on
  real data before it is used. Ectype's validation report shows where the synthetic data
  matches the original and where it does not.
