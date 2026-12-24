# Pixel Tree

A Christmas tree made entirely of numbers and symbols, with the sound of wind chimes. It grows from the ground up, turns on its lights, hangs its ornaments and finishes with the star, while the panel below types out the very code that draws it.

<p align="center">
  <img src="docs/preview.gif" width="360" alt="Christmas tree made of numbers that grows, lights up and gets decorated above a code panel">
</p>

Built in Python with NumPy and pygame. It uses no images or recordings: every cell is a character and every chime is computed.

## Installation

Requires Python 3.10 or later.

```bash
git clone https://github.com/KarlaPocasangre/pixel-tree.git
cd pixel-tree
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

On Windows, use `.venv\Scripts\python` and `.venv\Scripts\pip`.

## Usage

Watch the animation in a window:

```bash
.venv/bin/python pixel_tree.py
```

| Key | Action |
|---|---|
| `SPACE` | Restart |
| `P` | Pause or resume |
| `S` | Save a screenshot |
| `ESC` | Quit |

Save one 13-second loop as a vertical 1080x1920 video with sound:

```bash
.venv/bin/python pixel_tree.py --export pixel_tree.mp4
```

Options: `--scale 1` exports at 540x960, and `--fps` changes the frame rate.

## How it works

- **Scene:** a grid of 60x48 cells. Each one holds a character, a color and a background.
- **Tree:** a rotating 3D cone. The light at each point decides which digit represents it: `1` and `7` in the shadows, `8` and `0` in full light.
- **Ground ring:** its ones and zeros spell "Merry Christmas" in binary.
- **Code panel:** the program reads its own file and types the function that matches each moment.
- **Chimes:** tubes tuned to a pentatonic scale and synced to the animation, with a soft breeze and reverb behind them.

## Customization

The main settings are at the top of `pixel_tree.py`:

| Constant | What it changes |
|---|---|
| `MESSAGE` | The greeting and the binary text in the ring |
| `SIGNATURE` | The username and website |
| `T_TREE`, `T_LIGHTS`, `T_ORNAMENTS`, `T_STAR` | Timing, in seconds |
| `GREEN`, `RED`, `GOLD`, `BULBS` | Colors |

If you change the timing or the ornaments, regenerate the sound so it stays in sync:

```bash
.venv/bin/python chimes.py
```

## Files

```
pixel_tree.py      animation, window and export
chimes.py          generates the sound
chimes.wav         ready-to-use sound
docs/preview.gif   preview
```

## Author

[@KarlaPocasangre](https://github.com/KarlaPocasangre) · [karlapocasangre.dev](https://karlapocasangre.dev)

## License

[MIT](LICENSE). You may use, modify and share the code as long as you keep the copyright notice.
