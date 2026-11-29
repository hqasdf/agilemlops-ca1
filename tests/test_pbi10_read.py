import unittest
from src.pbi10_read import read_tables


class Cursor:
    def __init__(self): self.description=[]; self.calls=[]; self.rows=[]
    def __enter__(self): return self
    def __exit__(self,*args): pass
    def execute(self,sql):
        self.calls.append(sql)
        self.description=[('country_code',),('order_id',)]
        self.rows=[('MY','0001')]
    def fetchmany(self, size):
        rows=self.rows
        self.rows=[]
        return rows

class Connection:
    def __init__(self): self.c=Cursor()
    def cursor(self, cursor_class=None): return self.c

class ReadTests(unittest.TestCase):
    def test_reads_all_three_tables_without_losing_ids(self):
        c=Connection(); result=read_tables(c)
        self.assertEqual(set(result),{'customers','orders','labels'})
        self.assertEqual(result['orders'].iloc[0]['order_id'],'0001')
        self.assertEqual(len(c.c.calls),3)
        self.assertTrue(all(sql.startswith('SELECT ') for sql in c.c.calls))

    def test_reads_every_column_feature_preparation_needs_and_skips_the_rest(self):
        c=Connection(); read_tables(c)
        customers,orders,labels=c.c.calls
        for column in ('country_code','customer_id','first_order_datetime'):
            self.assertIn('`'+column+'`',customers)
        for column in ('country_code','order_id','order_date','order_value','num_items_ordered','collect_type','payment_method'):
            self.assertIn('`'+column+'`',orders)
        for column in ('country_code','order_id','customer_id','is_fraud'):
            self.assertIn('`'+column+'`',labels)
        self.assertNotIn('refund_value',orders)
        self.assertNotIn('num_associated_customers',customers)

