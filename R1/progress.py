from tqdm import tqdm

PINK = "#F92672"
ORANGE = "#FD971F"
GREEN = "#729C1F"


def progress(items, desc, colour=PINK, unit="post"):
    """Yield the items one by one while drawing a bar; the bar turns green at the end."""
    bar = tqdm(
        total=len(items),
        desc=desc,
        unit=unit,
        colour=colour,
        ascii=" ━",
        dynamic_ncols=True,
    )
    try:
        for item in items:
            yield item
            bar.update()
        bar.colour = GREEN
        bar.refresh()
    finally:
        bar.close()
