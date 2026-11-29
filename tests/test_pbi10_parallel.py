import os
import unittest

from src.pbi10_orchestrator import run_batch


def fake_train(member, tables, batch, tracking):
    """Module level so a new process can import it."""
    if member == 'nithish':
        raise RuntimeError('unavailable')
    if member == 'ephraim' and tables == 'crash':
        os._exit(3)
    import matplotlib
    assert matplotlib.get_backend().lower() == 'agg', matplotlib.get_backend()
    return [{'run_id': f'{member}-{os.getpid()}', 'model_uri': 'model'}]


def run(tables):
    return run_batch('batch1', 'https://mlflow.example', lambda: {}, lambda x: {}, lambda: tables,
                     fake_train, parallel=True)


class ParallelTrainingTests(unittest.TestCase):
    def test_each_member_runs_in_its_own_process_and_failures_stay_separate(self):
        result = run('tables')
        self.assertEqual(list(result['models']), ['han_qian', 'nithish', 'ephraim'])
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(result['models']['nithish']['error'], 'unavailable')
        ids = [result['models'][m]['runs'][0]['run_id'] for m in ('han_qian', 'ephraim')]
        processes = {i.rsplit('-', 1)[1] for i in ids}
        self.assertEqual(len(processes), 2)
        self.assertNotIn(str(os.getpid()), processes)

    def test_a_process_that_dies_only_fails_its_member(self):
        result = run('crash')
        self.assertEqual(result['models']['han_qian']['status'], 'success')
        self.assertEqual(result['models']['ephraim']['status'], 'failed')
        self.assertEqual(result['models']['ephraim']['error_type'], 'BrokenProcessPool')


if __name__ == '__main__':
    unittest.main()
