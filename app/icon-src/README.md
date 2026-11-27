# App icon

`design.py` renders `icon-1024.png` on Apple's icon grid (an 824 px continuous-corner squircle on a 1024 px canvas), so macOS shows it full size instead of putting it on a gray plate.

```sh
python3 design.py icon-1024.png        # needs Pillow
npx tauri icon icon-src/icon-1024.png -o src-tauri/icons   # from app/
```
