# GAM: подбор силы регуляризации C и числа узлов сплайна
import sys; sys.argv = ['x', '../Task_B_Sber/train.csv']
exec(open('exp1.py', encoding='utf-8').read().split('res = {}')[0])
for knots in [4, 6, 8, 12]:
    for C in [1, 3, 10, 100]:
        report(f'GAM knots={knots} C={C}', cv(gam(C, knots)))
