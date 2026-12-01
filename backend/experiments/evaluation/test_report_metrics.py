"""Offline checks for scoring and request timing; makes no API calls."""
import json
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.plots.dashboard import field_scores
from experiments.evaluation.evaluate_models import evaluate, constrain_json
from experiments.evaluation.schedule_equivalence import schedules_equivalent
from experiments.evaluation.compare_schedule import compare_results
import scheduling

EVENT = {'summary': 'Lunch', 'start': {'date': '2026-12-05'},
         'end': {'date': '2026-12-07'}, 'reminders': {'useDefault': False, 'overrides': []}}
EXPECTED = {'status': 'ready', 'events': [EVENT], 'clarifications': []}


class ReportMetricsTest(unittest.TestCase):
    def test_all_day_grouping_and_duplicates(self):
        combined = [copy.deepcopy(EVENT)]
        daily = []
        for start, end in [('2026-12-05', '2026-12-06'), ('2026-12-06', '2026-12-07')]:
            daily.append({**copy.deepcopy(EVENT), 'start': {'date': start}, 'end': {'date': end}})
        self.assertTrue(schedules_equivalent(daily[::-1], combined))
        self.assertFalse(schedules_equivalent(daily + daily[:1], combined))
        daily[0]['reminders']['overrides'] = [{'method': 'popup', 'minutes': 5}]
        self.assertFalse(schedules_equivalent(daily, combined))

    def test_count_until_and_missing_last_occurrence(self):
        expected = {**copy.deepcopy(EVENT),
                    'start': {'dateTime': '2027-03-06T10:00:00-06:00', 'timeZone': 'America/Chicago'},
                    'end': {'dateTime': '2027-03-06T12:00:00-06:00', 'timeZone': 'America/Chicago'},
                    'recurrence': ['RRULE:FREQ=WEEKLY;BYDAY=SA;COUNT=4']}
        actual = {**expected, 'recurrence': ['RRULE:FREQ=WEEKLY;BYDAY=SA;UNTIL=20270327T150000Z']}
        self.assertTrue(schedules_equivalent([actual], [expected]))
        self.assertTrue(compare_results({'status': 'ready', 'events': [actual]},
                                        {'status': 'ready', 'events': [expected]})['match'])
        actual['recurrence'] = ['RRULE:FREQ=WEEKLY;BYDAY=SA;UNTIL=20270327T145959Z']
        self.assertFalse(schedules_equivalent([actual], [expected]))
        actual['recurrence'] = ['RRULE:FREQ=WEEKLY;BYDAY=SA;UNTIL=2027-03-27T15:00:00Z']
        self.assertFalse(schedules_equivalent([actual], [expected]))

    def test_unbounded_is_not_equivalent_to_finite_or_oversized(self):
        infinite = {**EVENT, 'recurrence': ['RRULE:FREQ=WEEKLY;BYDAY=SA']}
        finite = {**EVENT, 'recurrence': ['RRULE:FREQ=WEEKLY;BYDAY=SA;COUNT=1000']}
        self.assertTrue(schedules_equivalent([infinite], [infinite]))
        self.assertFalse(schedules_equivalent([infinite], [finite]))
        huge = {**EVENT, 'recurrence': ['RRULE:FREQ=DAILY;COUNT=1000000']}
        self.assertFalse(schedules_equivalent([huge], [huge]))

    def test_strict_json_schema_keeps_local_limits_out_of_gateway_request(self):
        payload = constrain_json({'messages': [{'content': 'Scheduling rules'}]})
        schema = payload['response_format']['json_schema']
        self.assertTrue(schema['strict'])
        self.assertEqual(schema['schema']['required'], ['expected'])
        self.assertFalse(schema['schema']['additionalProperties'])
        self.assertNotIn('maxItems', json.dumps(schema))
        self.assertIn('No Markdown', payload['messages'][0]['content'])

    def test_optional_fields_and_missing_events(self):
        scores = dict(field_scores({'expected': EXPECTED, 'prediction': {'expected': EXPECTED}}))
        self.assertTrue(all(value == 1 for value in scores.values()))
        self.assertNotIn('description', scores)
        missing = dict(field_scores({'expected': EXPECTED, 'prediction': {'expected': {
            'status': 'no_event', 'events': [], 'clarifications': []}}}))
        self.assertEqual(missing['start date/time'], 0)
        self.assertNotIn('title', missing)

    def test_invalid_response_never_gets_no_event_credit(self):
        no_event = {'status': 'no_event', 'events': [], 'clarifications': []}
        self.assertTrue(all(value == 0 for _, value in field_scores({'expected': no_event, 'prediction': None})))

    def test_equivalent_timestamps_and_rule_order(self):
        expected = copy.deepcopy(EXPECTED)
        actual = copy.deepcopy(EXPECTED)
        for side, hour in [('start', 10), ('end', 11)]:
            expected['events'][0][side] = {'dateTime': f'2026-12-05T{hour}:00:00-06:00', 'timeZone': 'America/Chicago'}
            actual['events'][0][side] = {'dateTime': f'2026-12-05T{hour+6}:00:00Z', 'timeZone': 'America/Chicago'}
        expected['events'][0]['recurrence'] = ['RRULE:FREQ=WEEKLY;BYDAY=SA;COUNT=2']
        actual['events'][0]['recurrence'] = ['RRULE:COUNT=2;BYDAY=SA;FREQ=WEEKLY']
        self.assertTrue(all(value == 1 for _, value in field_scores({'expected': expected, 'prediction': {'expected': actual}})))

    def test_timing_excludes_comparison(self):
        case = {'id': 'timing', 'text': 'Lunch', 'expected': EXPECTED,
                'context': {'referenceTime': '2026-11-30T16:00:00Z', 'timeZone': 'America/Chicago'}}
        def fake_schedule(*args):
            scheduling.send_request('/fake', {})
            return {'expected': EXPECTED}
        # Pipeline start, request start/end, pipeline end.
        with tempfile.TemporaryDirectory() as temp, patch.object(scheduling, 'send_request', return_value={'usage': {}}), \
             patch.object(scheduling, 'schedule', side_effect=fake_schedule), \
             patch('experiments.evaluation.evaluate_models.time.perf_counter', side_effect=[1, 2, 5, 6]):
            output = Path(temp) / 'run'
            evaluate([case], ['fake'], 1, {}, output)
            row = json.loads((output / 'results.jsonl').read_text())
            self.assertEqual(row['seconds'], 3)
            self.assertEqual(row['pipeline_seconds'], 5)


if __name__ == '__main__':
    unittest.main()
