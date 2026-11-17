# Whiteboard Test Set — 20-Case Review Sheet

Check each item: does the gold tool call(s) match the user query given the available tools? Mark `[x]` if unambiguous and accurate, or write a note if anything looks off.

## 1. `wb_046` (multiple)
- **Available tools:** `move_element, resize_element, update_style, delete_elements`
- **User query:** Make rect_login semi-transparent with opacity 0.6 and a navy border.
- **Gold answer:**
```json
[{"name": "update_style", "arguments": {"element_id": "rect_login", "stroke_color": "navy", "opacity": 0.6}}]
```
- **Check:** [ ] Unambiguous & correct  |  **Notes:**

## 2. `wb_016` (simple)
- **Available tools:** `add_text`
- **User query:** Place the label 'v1.0.4-rc2' at (820, 740) in font size 12.
- **Gold answer:**
```json
[{"name": "add_text", "arguments": {"content": "v1.0.4-rc2", "x": 820, "y": 740, "font_size": 12}}]
```
- **Check:** [ ] Unambiguous & correct  |  **Notes:**

## 3. `wb_123` (parallel)
- **Available tools:** `add_rectangle, add_circle, add_sticky_note, add_text, connect_elements, move_element, resize_element, update_style, delete_elements, clear_canvas`
- **User query:** Resize banner_top to 1000x80 and move banner_top to (0, 0).
- **Gold answer:**
```json
[{"name": "resize_element", "arguments": {"element_id": "banner_top", "width": 1000, "height": 80}}, {"name": "move_element", "arguments": {"element_id": "banner_top", "x": 0, "y": 0}}]
```
- **Check:** [ ] Unambiguous & correct  |  **Notes:**

## 4. `wb_139` (no-tool)
- **Available tools:** `add_rectangle, add_circle, add_sticky_note, add_text, connect_elements, move_element, resize_element, update_style, delete_elements, clear_canvas`
- **User query:** Leave a review comment thread on box_payment asking about idempotency keys.
- **Gold answer:**
```json
[]
```
- **Check:** [ ] Unambiguous & correct  |  **Notes:**

## 5. `wb_140` (no-tool)
- **Available tools:** `add_rectangle, add_circle, add_sticky_note, add_text, connect_elements, move_element, resize_element, update_style, delete_elements, clear_canvas`
- **User query:** Create a second whiteboard tab named 'Sequence Diagrams'.
- **Gold answer:**
```json
[]
```
- **Check:** [ ] Unambiguous & correct  |  **Notes:**

## 6. `wb_138` (no-tool)
- **Available tools:** `add_rectangle, add_circle, add_sticky_note, add_text, connect_elements, move_element, resize_element, update_style, delete_elements, clear_canvas`
- **User query:** Search the canvas for every sticky note mentioning 'Redis'.
- **Gold answer:**
```json
[]
```
- **Check:** [ ] Unambiguous & correct  |  **Notes:**

## 7. `wb_002` (simple)
- **Available tools:** `add_rectangle`
- **User query:** Create a 200 by 100 rectangle at origin (0, 0).
- **Gold answer:**
```json
[{"name": "add_rectangle", "arguments": {"x": 0, "y": 0, "width": 200, "height": 100}}]
```
- **Check:** [ ] Unambiguous & correct  |  **Notes:**

## 8. `wb_113` (parallel)
- **Available tools:** `add_rectangle, add_circle, add_sticky_note, add_text, connect_elements, move_element, resize_element, update_style, delete_elements, clear_canvas`
- **User query:** Draw a border rectangle at (20, 20) width 900 height 600 with stroke_color #dadce0, and add 18pt bold text 'VPC Private Subnet' at (36, 36).
- **Gold answer:**
```json
[{"name": "add_rectangle", "arguments": {"x": 20, "y": 20, "width": 900, "height": 600, "stroke_color": "#dadce0"}}, {"name": "add_text", "arguments": {"content": "VPC Private Subnet", "x": 36, "y": 36, "font_size": 18, "bold": true}}]
```
- **Check:** [ ] Unambiguous & correct  |  **Notes:**

## 9. `wb_015` (simple)
- **Available tools:** `add_text`
- **User query:** Insert non-bold 14pt text 'Latency budget: <50ms' at x=520, y=380.
- **Gold answer:**
```json
[{"name": "add_text", "arguments": {"content": "Latency budget: <50ms", "x": 520, "y": 380, "font_size": 14, "bold": false}}]
```
- **Check:** [ ] Unambiguous & correct  |  **Notes:**

## 10. `wb_049` (multiple)
- **Available tools:** `add_rectangle, add_circle, add_sticky_note, add_text, connect_elements, move_element, resize_element, update_style, delete_elements, clear_canvas`
- **User query:** Draw a circle at (400, 400) with radius 60 and fill color lavender.
- **Gold answer:**
```json
[{"name": "add_circle", "arguments": {"cx": 400, "cy": 400, "radius": 60, "fill_color": "lavender"}}]
```
- **Check:** [ ] Unambiguous & correct  |  **Notes:**

## 11. `wb_047` (multiple)
- **Available tools:** `delete_elements, clear_canvas, move_element, update_style`
- **User query:** Remove only sticky_old_1 and sticky_old_2, keeping everything else on the board.
- **Gold answer:**
```json
[{"name": "delete_elements", "arguments": {"element_ids": ["sticky_old_1", "sticky_old_2"]}}]
```
- **Check:** [ ] Unambiguous & correct  |  **Notes:**

## 12. `wb_018` (simple)
- **Available tools:** `connect_elements`
- **User query:** Draw a single-headed arrow from node_1 to node_2 labeled 'gRPC'.
- **Gold answer:**
```json
[{"name": "connect_elements", "arguments": {"from_id": "node_1", "to_id": "node_2", "arrow_style": "single", "label": "gRPC"}}]
```
- **Check:** [ ] Unambiguous & correct  |  **Notes:**

## 13. `wb_008` (simple)
- **Available tools:** `add_circle`
- **User query:** Create a circle labeled 'End' at x=900, y=500 with radius 50.
- **Gold answer:**
```json
[{"name": "add_circle", "arguments": {"cx": 900, "cy": 500, "radius": 50, "label": "End"}}]
```
- **Check:** [ ] Unambiguous & correct  |  **Notes:**

## 14. `wb_127` (no-tool)
- **Available tools:** `move_element, resize_element, delete_elements, clear_canvas`
- **User query:** Undo the last three edits I made on the board.
- **Gold answer:**
```json
[]
```
- **Check:** [ ] Unambiguous & correct  |  **Notes:**

## 15. `wb_088` (parallel)
- **Available tools:** `add_rectangle, add_circle, add_sticky_note, add_text, connect_elements, move_element, resize_element, update_style, delete_elements, clear_canvas`
- **User query:** Create three retro sticky notes at y=120: a green one at x=60 saying 'Went Well', a pink one at x=300 saying 'To Improve', and a blue one at x=540 saying 'Action Items'.
- **Gold answer:**
```json
[{"name": "add_sticky_note", "arguments": {"text": "Went Well", "x": 60, "y": 120, "color": "green"}}, {"name": "add_sticky_note", "arguments": {"text": "To Improve", "x": 300, "y": 120, "color": "pink"}}, {"name": "add_sticky_note", "arguments": {"text": "Action Items", "x": 540, "y": 120, "color": "blue"}}]
```
- **Check:** [ ] Unambiguous & correct  |  **Notes:**

## 16. `wb_075` (multiple)
- **Available tools:** `add_rectangle, add_circle, add_sticky_note, add_text, connect_elements, move_element, resize_element, update_style, delete_elements, clear_canvas`
- **User query:** Clear the whiteboard completely; confirm=true.
- **Gold answer:**
```json
[{"name": "clear_canvas", "arguments": {"confirm": true}}]
```
- **Check:** [ ] Unambiguous & correct  |  **Notes:**

## 17. `wb_091` (parallel)
- **Available tools:** `add_rectangle, add_circle, add_sticky_note, add_text, connect_elements, move_element, resize_element, update_style, delete_elements, clear_canvas`
- **User query:** Draw two rectangles: 'Producer' at (80, 150) size 160x80, and 'Broker' at (340, 150) size 160x80.
- **Gold answer:**
```json
[{"name": "add_rectangle", "arguments": {"x": 80, "y": 150, "width": 160, "height": 80, "label": "Producer"}}, {"name": "add_rectangle", "arguments": {"x": 340, "y": 150, "width": 160, "height": 80, "label": "Broker"}}]
```
- **Check:** [ ] Unambiguous & correct  |  **Notes:**

## 18. `wb_084` (multiple)
- **Available tools:** `add_sticky_note, add_rectangle, add_text`
- **User query:** Drop a blue sticky note at (830, 140) reading 'Benchmark p99 latency'.
- **Gold answer:**
```json
[{"name": "add_sticky_note", "arguments": {"text": "Benchmark p99 latency", "x": 830, "y": 140, "color": "blue"}}]
```
- **Check:** [ ] Unambiguous & correct  |  **Notes:**

## 19. `wb_087` (parallel)
- **Available tools:** `update_style, delete_elements, clear_canvas`
- **User query:** Set opacity of box_1 to 0.5 and delete old_box_2 and old_box_3.
- **Gold answer:**
```json
[{"name": "update_style", "arguments": {"element_id": "box_1", "opacity": 0.5}}, {"name": "delete_elements", "arguments": {"element_ids": ["old_box_2", "old_box_3"]}}]
```
- **Check:** [ ] Unambiguous & correct  |  **Notes:**

## 20. `wb_158` (no-tool)
- **Available tools:** `add_rectangle, add_circle, add_sticky_note, add_text, connect_elements, move_element, resize_element, update_style, delete_elements, clear_canvas`
- **User query:** How many elements are currently on this whiteboard?
- **Gold answer:**
```json
[]
```
- **Check:** [ ] Unambiguous & correct  |  **Notes:**
