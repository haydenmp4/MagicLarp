"""Summarize local native-host traces from MAGICLARP_PROFILE=1, without source paths."""
from app.runtime import HOME
import csv,statistics as st
from collections import defaultdict, Counter

def trace(filename):
    batches=defaultdict(list)
    with (HOME/filename).open() as f:
        for row in csv.reader(f):
            if row:batches[row[0]].append(row[1:])
    return batches

if __name__=="__main__":
    for pid,rows in trace("render-times.csv").items():
        if len(rows)<40:continue
        print('Host',pid,len(rows),Counter(r[1] for r in rows))
        for hit in ['0','1','2','3']:
            values=[list(map(float,r[2:])) for r in rows if r[1]==hit]
            if values:
                print(['live','ram','disk','frozen'][int(hit)], 'median ms',*(round(st.median(col),3) for col in zip(*values)))
    for pid,rows in trace("worker-times.csv").items():
        if len(rows)<50:continue
        for kind in sorted({r[1] for r in rows}):
            values=[list(map(float,r[2:])) for r in rows if r[1]==kind]
            print('Worker',pid,kind,len(values),'median',*(round(st.median(col),3) for col in zip(*values)))

