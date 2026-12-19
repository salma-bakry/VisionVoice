from statistics import median


def rebuild_text(items):
    if not items:
        return ""

    # Group characters into lines
    lines = []

    for item in sorted(items, key=lambda item: item["box"][1]):
        x, y, w, h = item["box"]

        for line in lines:
            _, ly, _, lh = line[0]["box"]

            overlap = min(y + h, ly + lh) - max(y, ly)

            if overlap >= 0.5 * min(h, lh):
                line.append(item)
                break
        else:
            lines.append([item])

    # Sort lines from top to bottom
    lines.sort(key=lambda line: min(i["box"][1] for i in line))

    result = []

    for line in lines:
        line.sort(key=lambda item: item["box"][0])

        # Estimate the gap that indicates a space
        space_threshold = 0.3 * median(
            item["box"][3] for item in line
        )

        text = ""
        previous_right = None

        for item in line:
            x, y, w, h = item["box"]

            if previous_right is not None:
                if x - previous_right > space_threshold:
                    text += " "

            text += item["char"]
            previous_right = x + w

        result.append(text)

    return "\n".join(result)


# Standalone test using simulated characters
if __name__ == "__main__":
    characters = [
        {"char": "I", "box": (13, 10, 8, 20)},
        {"char": "H", "box": (0, 10, 10, 20)},
        {"char": "A", "box": (36, 10, 10, 20)},
        {"char": "L", "box": (49, 10, 10, 20)},
        {"char": "L", "box": (62, 10, 10, 20)},
        {"char": "O", "box": (0, 45, 10, 20)},
        {"char": "K", "box": (13, 45, 10, 20)},
    ]

    print(rebuild_text(characters))