"""JIS X 0208 level-one kanji in ku-ten order (16-01 through 47-51)."""


def level_one():
    return ''.join(bytes((ku + 0xa0, ten + 0xa0)).decode('euc_jp')
                   for ku in range(16, 48)
                   for ten in range(1, 52 if ku == 47 else 95))


def level_two():
    """JIS X 0208 level-two kanji in ku-ten order (48-01 through 84-06)."""
    return ''.join(bytes((ku + 0xa0, ten + 0xa0)).decode('euc_jp')
                   for ku in range(48, 85)
                   for ten in range(1, 7 if ku == 84 else 95))
