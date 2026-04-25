import sys
name = sys.argv[1]
with open(name, 'w') as f:
    f.write(sys.stdin.read())
print('wrote', name)
