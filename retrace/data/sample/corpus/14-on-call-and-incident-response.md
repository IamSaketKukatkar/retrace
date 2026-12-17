# On-Call and Incident Response

Policy owner: Engineering, with Customer Operations. Our customers depend on forecasts and dispatch schedules every hour of every day. This section describes how on-call works, how we respond to customer-affecting incidents, and how on-call engineers are compensated.

## Who is on call

Engineers in product and platform teams join their team's on-call rotation after completing on-call training and shadowing at least two rotations. Rotations last one week, from Monday 10:00 to the following Monday 10:00 local time. Each rotation has a primary and a secondary on-call engineer. Nobody should be primary on call for more than one week in any four-week period.

You can swap shifts with a teammate at any time; update the schedule in the incident tool so that pages reach the right person.

## Response expectations

When you are paged, acknowledge the page within 15 minutes. If the primary does not acknowledge within 15 minutes, the page escalates to the secondary, and after 30 minutes to the engineering manager. While on call, keep your laptop and phone with you and stay within reach of a reliable internet connection.

## Incident severity

We classify customer-affecting incidents by severity.

**SEV1**: a customer cannot run forecasts or dispatch, or data is at risk. All hands: the incident commander joins immediately and status updates go to affected customers every 30 minutes.

**SEV2**: a major feature is degraded for one or more customers, but a workaround exists. Status updates go to affected customers every 2 hours.

**SEV3**: a minor issue with limited customer impact, handled during working hours.

The first responder sets the initial severity. Anyone may raise the severity; only the incident commander may lower it.

## Incident roles

For SEV1 and SEV2 incidents, the first responder appoints an incident commander, who coordinates the response but does not debug, and a communications lead, who handles updates to customers and to the rest of the company. Customer Operations provides the communications lead during business hours.

## After an incident

Every SEV1 and SEV2 incident gets a written post-incident review within 5 business days. Reviews are blameless: they focus on how our systems and processes allowed the problem to happen, not on who made a mistake. Action items from reviews are tracked in the engineering backlog and reviewed weekly by engineering managers.

## On-call compensation

Employees in an on-call rotation receive an on-call stipend of 400 US dollars for each week they serve as primary, and 200 US dollars for each week as secondary. In addition, if you are paged outside working hours and spend more than one hour on an incident, you may take the same amount of time off in lieu within the following month. On-call employees also receive the monthly phone allowance described in the Remote Work section.

On public holidays, the stipend for the day is doubled.

## Wellbeing on call

On-call work can be tiring. If you were paged during the night, start your next working day late or take the morning off; you do not need to ask. Engineering managers review paging volume every month, and any rotation that averages more than 5 pages outside working hours per week is treated as a problem to fix, not a fact of life.
