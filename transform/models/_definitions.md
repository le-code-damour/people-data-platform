# Definitions

One definition per term. Column and model descriptions reference these blocks with
`{{ doc("...") }}` instead of restating them, so dbt docs, the YAML and the generator
can't drift apart. Change a definition here, and only here.

## Requisitions

{% docs requisition %}
One company job posting (one USAJOBS announcement, keyed by its control number). A
requisition has one or more openings.
{% enddocs %}

{% docs opening %}
One position to fill on a requisition. Each opening has its own approved date and its
own time-to-fill clock; on long-open postings, openings are approved in stages.
{% enddocs %}

{% docs openings_to_fill %}
Openings on the requisition: the posted number, a "Few"/"Many" estimate, or 1 when the
posting left it blank (see openings_source).
{% enddocs %}

{% docs openings_source %}
Where openings_to_fill came from: `posted` (a number on the posting), `estimated`
("Few" or "Many" converted with map_openings_text) or `defaulted` (blank, set to 1).
{% enddocs %}

{% docs posting_audience %}
Who may apply: `Open` (the posting lists "The public") or `Restricted` (everything
else, such as current federal employees or preference programs). Restricted does not
mean internal: most Restricted applicants work elsewhere in the government. Whether a
candidate is internal is a per-candidate fact (candidate_type).
{% enddocs %}

{% docs requisition_status %}
The requisition's outcome, mapped from the posting's USAJOBS status:

- `Filled`: a candidate was selected ("Candidate selected").
- `Cancelled`: the employer withdrew the posting ("Job canceled").
- `Closed - outcome unknown`: the posting closed with no recorded selection ("Job closed").
- `Under review - outcome unknown`: applications were still under review when the data
  was pulled; many of these are years old.
- `Open`: still accepting applications when the data was pulled.
{% enddocs %}

{% docs is_outcome_known %}
True when the posting's status records an outcome (`Filled` or `Cancelled`); false for
`Closed - outcome unknown`, `Under review - outcome unknown` and `Open`.
{% enddocs %}

{% docs is_filled_known_outcome %}
True if the requisition was filled, false if cancelled, null when the outcome is
unknown (see is_outcome_known).
{% enddocs %}

{% docs is_filled_status %}
True when the requisition_status is `Filled`; false otherwise, including when the
outcome is unknown. Not the same as is_filled (null when the outcome is unknown):
count filled requisitions with this flag, and divide by known outcomes
(is_outcome_known) for a fill rate.
{% enddocs %}

## Job architecture

{% docs business_unit %}
One of the company's four business units, each a whole Navy command: Ship Systems
(SHIP), Information Systems (INFO), Strategic Programs (STRAT) and Research (RSCH).
{% enddocs %}

{% docs job_function %}
The broadest grouping of work (13 functions, such as Engineering or Finance), mapped
from the requisition's primary (first listed) job series.
{% enddocs %}

{% docs job_family %}
A grouping of related job series within a job function (57 families).
{% enddocs %}

{% docs level_code %}
Company level, L1 (entry) to L10 (executive), from the posting's lowest grade
converted to its equivalent GS grade (map_pay_plan_grade_equivalence), then to a level
(map_level).
{% enddocs %}

## Candidates (synthetic)

{% docs candidate_type %}
`external` (not employed by the company when applying) or `internal` (a current
employee). Internal fills count as opening fills, not company hires.
{% enddocs %}

{% docs fill_type %}
How an opening is filled: `internal` (by a current employee), `external` (by a hire),
or null when the opening is not filled.
{% enddocs %}

{% docs application_source %}
How the candidate came to apply: job_board, company_marketing, direct_application,
sourced (a recruiter reached out), referral (an employee referred them), career_site,
agency or campus_and_other.
{% enddocs %}

{% docs candidate_stage %}
The furthest stage a candidate reached, in order:

1. `Applied`: the application was received and reviewed.
2. `Recruiter screen`: passed application review; a recruiter screened them.
3. `Hiring manager review`: passed the recruiter screen; the hiring manager reviewed them.
4. `Interview`: the hiring manager chose to interview them.
5. `Offer`: they received an offer.
{% enddocs %}

{% docs candidate_outcome %}
How the candidate's application ended:

- `Hired`: accepted an offer.
- `Offer declined`: received an offer and turned it down.
- `Rejected`: the company turned them down at their furthest stage.
- `Withdrew`: they left the process before an offer.
- `Not selected`: a finalist who would have received an offer, but the openings went to
  other candidates (including openings filled internally).
- `Position filled`: still in the process when the requisition's last opening was
  filled; the pipeline closed.
- `Position closed`: still in the process when a requisition that made no hire closed
  (cancelled, or closed without a selection). The requisition_status says which.
- `In process`: still in the process when the data ends; no outcome date.
{% enddocs %}

{% docs was_offer_eligible %}
True when the candidate passed every stage on the configured pass rates and would
receive an offer if one was available. Nearly every offer goes to an offer-eligible
candidate; the rare exceptions come from requisitions whose pool ran out.
{% enddocs %}

{% docs evergreen_role %}
A role recruited for continuously: a chain of postings open 180 days or more with the
same business unit, job series, level range and job title, each reposted within six
months of the previous one closing. Candidates move between the role's requisitions,
across its postings, keeping one stage history. Every other posting is a role of its own.
{% enddocs %}

{% docs application_move %}
A candidate's application moving from one requisition to the next for the same role,
because their requisition was filled or the role was reposted. The application and its
stage history carry over. A candidate who applies to two roles has two applications.
{% enddocs %}
