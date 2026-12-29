import re, sys
p = sys.argv[1]
s = open(p).read()
# 1. Remove redundant banner printf("===== Profiling ... =====\n");
s = re.sub(r"^\s*printf\(\"===== Profiling [^\"]*=====(?:\\n)?\"\);\s*$", "", s, flags=re.M)
# 2. Move *_prefix string arrays out of .rodata (32KB L2 priv0) into .l2_data (L2 shared)
s = re.sub(r"(const char\s+\w+_prefix\s*\[\])", r"__attribute__((section(\".l2_data\"))) \1", s)
s = re.sub(r"(char\s+const\s+\*\s*\w+_prefix\s*=\s*)(\"[^\"]*\")", r"static __attribute__((section(\".l2_data\"))) const char \g<1>_arr[] = \2; \1\g<1>_arr", s)
open(p, "w").write(s)
print("Patched", p, "len=", len(s))
