# Campaign decision memo

**Decision** · Take a simple men's merchandise email and the trained targeting rule into a fresh randomized pilot alongside a no-email holdout. If only one email treatment is feasible, start with the fixed creative. It has lower operational complexity and the strongest point estimate. The historical test does not establish that targeting is worse.

## User and workflow

A lifecycle manager has to choose whom to contact and defend a campaign budget to finance. High conversion among existing loyal buyers can occur even without marketing. The relevant question is how much those buyers spend because of the email. The workflow starts from a randomized control, shows the incremental economics, allows a direct comparison and exports the assumptions behind the decision.

## What would change the decision?

- **Higher delivery cost.** At 40% gross margin, the men's email breaks even at roughly $0.308 per send on this holdout. Suppress sends when expected incremental contribution falls below zero. Changing cost can change the trained rule.
- **Noisy segment results.** The targeted strategy assigns five groups to the men's email and three to the women's at the default inputs. Overall targeting lift has a range spanning zero. Group-level estimates are especially uncertain.
- **Audience mismatch.** This 2008 test followed prior customers for two weeks. A change in product, consent status, season, channel or past purchasing behavior calls for a new estimate.

## Proposed pilot

| Decision | Proposed protocol |
|---|---|
| Eligibility | Consenting, marketable recent buyers. Exclude suppressions and overlapping campaigns before assignment. |
| Allocation | Randomize customers once within the eight predefined groups, with equal shares for holdout, fixed creative and frozen targeting. Keep assignments stable. |
| Primary metric | 14-day incremental contribution per assigned customer after returns, discounts and messaging cost. Keep suppressed sends in the targeted arm denominator. |
| Diagnostics | Track assignment, attempted sends, deliveries, visits, purchases and refunds. Validate eligible counts and allocation before examining outcomes. |
| Guardrails | Set acceptable limits for spam complaints, opt-outs, returns and repeat purchases with the business owner before launch. Pause if they are breached. |
| Sample requirement | Choose the smallest useful difference in contribution after implementation cost. Use a recent variance estimate and multiplicity-adjusted power calculation to set the sample in advance. |
| Readout | Wait until all customers complete follow-up. Apply the prespecified correction and compare both treatments with control and each other. |
| Decision rule | Choose targeting only if it beats the fixed campaign by enough to cover extra operating costs, both economic and guardrail criteria pass, and the evidence is sufficiently precise. Keep the holdout if the result is inconclusive. |

## Event contract

Use a pseudonymous customer key, assignment timestamp, experiment ID, group and arm for every assignment. Link send status, cost, order ID, net item value and refund events by customer and time. Deduplicate deliveries and orders. Preserve customers with no events through a left join. Review follow-up completeness and exclusion counts before calculating lift. The prototype has no live tracking, external messaging or identifiable customer data.
