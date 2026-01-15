from core.log.module import flatten_dict


def test_flatten_dict():
    nested_dict = {
        "a": 1,
        "b": {
            "c": 2,
            "d": {
                "e": 3,
                "f": 4,
            },
        },
        "g": 5,
        "h": [{"i": 6}, {"j": 7}],
    }

    flattened = flatten_dict(nested_dict)

    expected = {
        "a": 1,
        "b.c": 2,
        "b.d.e": 3,
        "b.d.f": 4,
        "g": 5,
        "h.0.i": 6,
        "h.1.j": 7,
    }

    assert flattened == expected
