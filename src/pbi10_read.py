"""Read the columns retraining needs from the current PBI 04 tables."""
import pandas as pd
from pymysql.cursors import SSCursor
from src.pbi10_db_contract import COLUMNS

# Columns that feature preparation never reads. Leaving them in the database shortens
# the full-history read and lowers memory use.
UNUSED = {
    'customers': {'mobile_verified', 'num_orders_last_50days', 'num_cancelled_orders_last_50days',
                  'num_refund_orders_last_50days', 'total_payment_last_50days',
                  'num_associated_customers'},
    'orders': {'refund_value'},
    'labels': set(),
}


def read_tables(connection, chunk_size=50000):
    if chunk_size < 1:
        raise ValueError('chunk_size must be positive')
    frames={}
    # A streaming cursor avoids holding every row twice while the frames are built.
    with connection.cursor(SSCursor) as cursor:
        for table in ('customers','orders','labels'):
            columns=', '.join('`'+column+'`' for column in COLUMNS[table] if column not in UNUSED[table])
            cursor.execute('SELECT '+columns+' FROM `'+table+'`')
            result_columns=[item[0] for item in cursor.description]
            chunks=[]
            while True:
                rows=cursor.fetchmany(chunk_size)
                if not rows: break
                chunks.append(pd.DataFrame.from_records(rows,columns=result_columns))
            frames[table]=pd.concat(chunks,ignore_index=True) if chunks else pd.DataFrame(columns=result_columns)
    return frames

