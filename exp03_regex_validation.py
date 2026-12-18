import re

patterns = {
    "Email":    r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}',
    "Mobile":   r'[6-9]\d{9}',
    "Landline": r'0\d{2,4}-\d{6,8}',
}
data = {
    "Email":    ["john.doe@example.com", "noatsign.com", "user@.co.in", "a@b@c.com", "info@site.c", "team@project.io"],
    "Mobile":   ["9876543210", "0123456789", "123456789", "99999999999", "abcdefghij", "7766554433"],
    "Landline": ["022-23456789", "080-26543", "01145678901", "0612-3344A211", "080/23456789", "0731-227788"],
}
for kind, items in data.items():
    valid = [x for x in items if re.fullmatch(patterns[kind], x)]
    invalid = [x for x in items if x not in valid]
    print(f"\n== {kind} ==\nValid:   {valid}\nInvalid: {invalid}")
