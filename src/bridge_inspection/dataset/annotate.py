"""Open the local bridge image annotation and review window."""

import argparse
import csv
from pathlib import Path
import sys
import tkinter as tk
from tkinter import messagebox, simpledialog, ttk

from PIL import Image, ImageOps, ImageTk

from .review import ReviewManifest, load_provenance
from .validate import CONDITION_LABELS, IMAGE_FORMATS, LABELS, QUALITY, SPLITS, STATUSES, resolve_image_path

LABEL_ORDER = tuple(sorted(LABELS - CONDITION_LABELS)) + tuple(sorted(CONDITION_LABELS))


class AnnotationWindow:
    def __init__(self, root, manifest, data_root, provenance):
        self.root = root
        self.manifest = manifest
        self.data_root = data_root
        self.provenance = provenance
        self.image = None
        self.photo = None
        self.fields = {}
        self.labels = {}
        self.confirmed = tk.BooleanVar(root)
        self.full_resolution = tk.BooleanVar(root)
        self.position = tk.StringVar(root)
        self.summary = tk.StringVar(root)
        self.status = tk.StringVar(root)
        root.title("Bridge Dataset Review")
        root.geometry("1100x700")
        root.minsize(800, 600)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.build()
        self.show(manifest.next_unverified() or 0)

    def build(self):
        panel = ttk.Frame(self.root, padding=12)
        panel.pack(fill="both", expand=True)
        panel.columnconfigure(0, weight=1)
        panel.rowconfigure(2, weight=1)
        ttk.Label(panel, textvariable=self.position).grid(row=0, column=0, columnspan=2, sticky="w")
        ttk.Label(panel, textvariable=self.summary).grid(row=1, column=0, columnspan=2, sticky="w", pady=(2, 8))

        viewer = ttk.Frame(panel)
        viewer.grid(row=2, column=0, sticky="nsew", padx=(0, 12))
        viewer.columnconfigure(0, weight=1)
        viewer.rowconfigure(0, weight=1)
        self.canvas = tk.Canvas(viewer, background="#22252b", highlightthickness=0)
        xbar = ttk.Scrollbar(viewer, orient="horizontal", command=self.canvas.xview)
        ybar = ttk.Scrollbar(viewer, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(xscrollcommand=xbar.set, yscrollcommand=ybar.set)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        xbar.grid(row=1, column=0, sticky="ew")
        ybar.grid(row=0, column=1, sticky="ns")
        self.canvas.bind("<Configure>", lambda event: self.render())
        ttk.Checkbutton(
            viewer, text="Full resolution (1:1)", variable=self.full_resolution, command=self.render
        ).grid(row=2, column=0, sticky="w", pady=(6, 0))

        form = ttk.Frame(panel)
        form.grid(row=2, column=1, sticky="new")
        form.columnconfigure(1, weight=1)
        field_specs = (
            ("bridge_component", "Bridge component", None),
            ("damage_location", "Damage location", None),
            ("visual_evidence_description", "Visible evidence", "multiline"),
            ("image_quality", "Image quality", sorted(QUALITY)),
            ("reviewer_notes", "Reviewer notes", "multiline"),
            ("license_or_permission", "License / permission", None),
            ("verification_status", "Verification status", sorted(STATUSES)),
            ("evaluation_split", "Evaluation split", ("unassigned", *sorted(SPLITS - {"unassigned"}))),
        )
        for index, (key, label, kind) in enumerate(field_specs):
            ttk.Label(form, text=label).grid(row=index, column=0, sticky="nw", padx=(0, 8), pady=4)
            if kind == "multiline":
                field = tk.Text(form, height=3, width=31, wrap="word")
                widget = field
            else:
                field = tk.StringVar(self.root)
                if kind is None:
                    widget = ttk.Entry(form, textvariable=field, width=34)
                else:
                    widget = ttk.Combobox(form, textvariable=field, values=kind, state="readonly", width=31)
            self.fields[key] = field
            widget.grid(row=index, column=1, sticky="ew", pady=2)

        # Some upstream URLs contain the source label in the folder name.
        self.fields["source_url"] = tk.StringVar(self.root)
        self.fields["license_or_permission"].trace_add("write", lambda *_: self.confirmed.set(False))
        self.fields["source_url"].trace_add("write", lambda *_: self.confirmed.set(False))
        ttk.Checkbutton(
            form, text="I confirmed permission for this evaluation", variable=self.confirmed
        ).grid(row=8, columnspan=2, sticky="w", pady=(4, 8))
        damages = ttk.LabelFrame(form, text="Visible damage types", padding=5)
        damages.grid(row=9, columnspan=2, sticky="ew")
        for index, key in enumerate(LABEL_ORDER):
            value = self.labels[key] = tk.BooleanVar(self.root)
            ttk.Checkbutton(
                damages, text=key.replace("_", " ").capitalize(), variable=value,
                command=lambda selected=key: self.select_label(selected),
            ).grid(row=index // 2, column=index % 2, sticky="w", padx=(0, 8))
        ttk.Button(form, text="Reveal source labels", command=self.reveal).grid(row=10, columnspan=2, sticky="w", pady=8)

        controls = ttk.Frame(panel)
        controls.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(10, 4))
        for name, command in (
            ("Previous", lambda: self.move(-1)), ("Next", lambda: self.move(1)),
            ("Save", self.save), ("Skip", self.skip),
        ):
            ttk.Button(controls, text=name, command=command).pack(side="left", padx=(0, 6))
        ttk.Label(panel, textvariable=self.status, wraplength=740).grid(row=4, column=0, columnspan=2, sticky="w")

    def select_label(self, selected):
        if not self.labels[selected].get():
            return
        for key, value in self.labels.items():
            if key != selected and (key in CONDITION_LABELS or selected in CONDITION_LABELS):
                value.set(False)

    def show(self, index):
        self.index = index
        row = self.manifest.rows[index]
        for key, field in self.fields.items():
            if isinstance(field, tk.Text):
                field.delete("1.0", "end")
                field.insert("1.0", row[key])
            else:
                field.set(row[key].strip())
        labels = {label.strip() for label in row["visible_damage_types"].split("|")}
        for key, value in self.labels.items():
            value.set(key in labels)
        self.confirmed.set(row["verification_status"].strip() == "verified")
        self.initial = self.edits()
        self.full_resolution.set(False)
        self.image = None
        try:
            path = resolve_image_path(row["image_path"].strip(), self.data_root)
            with Image.open(path, formats=IMAGE_FORMATS) as source:
                if source.format != Image.registered_extensions().get(path.suffix.lower()):
                    raise ValueError("The file extension does not match the image format.")
                if source.width * source.height > 40_000_000 or getattr(source, "n_frames", 1) != 1:
                    raise ValueError("Expected a single image frame of at most 40 megapixels.")
                self.image = ImageOps.exif_transpose(source).convert("RGB")
            self.status.set(f"{self.image.width} × {self.image.height} px")
        except (OSError, ValueError, RuntimeError, SyntaxError, Image.DecompressionBombError) as exc:
            self.status.set(f"Image unavailable: {exc}")
        self.position.set(f"Image {index + 1} of {len(self.manifest.rows)}  |  {row['image_id']}")
        self.update_summary()
        self.canvas.xview_moveto(0)
        self.canvas.yview_moveto(0)
        self.render()

    def render(self):
        self.canvas.delete("all")
        if self.image is None:
            self.photo = None
            self.canvas.configure(scrollregion=(0, 0, 0, 0))
            return
        width = max(1, self.canvas.winfo_width())
        height = max(1, self.canvas.winfo_height())
        display = self.image if self.full_resolution.get() else ImageOps.contain(self.image, (width, height))
        self.photo = ImageTk.PhotoImage(display, master=self.root)
        x, y = max(0, (width - display.width) // 2), max(0, (height - display.height) // 2)
        self.canvas.create_image(x, y, image=self.photo, anchor="nw")
        self.canvas.configure(scrollregion=(0, 0, max(width, display.width), max(height, display.height)))

    def edits(self):
        edits = {
            key: (field.get("1.0", "end-1c") if isinstance(field, tk.Text) else field.get()).strip()
            for key, field in self.fields.items()
        }
        edits["visible_damage_types"] = "|".join(key for key in LABEL_ORDER if self.labels[key].get())
        return edits

    def update_summary(self):
        status, splits = self.manifest.counts()
        self.summary.set(
            f"Verified {status['verified']}   Unverified {status['unverified']}   "
            f"Development {splits['development']}   Test {splits['test']}   Unassigned {splits['unassigned']}"
        )

    def reveal(self):
        row = self.manifest.rows[self.index]
        item = self.provenance.get(row["image_id"])
        if item is None:
            details = "No saved upstream annotation for this image."
        else:
            labels = ", ".join(item.get("source_labels", [])) or "None listed"
            group = item.get("group_id") or "Unavailable"
            details = (
                f"Source labels: {labels}\nOriginal ID: {item.get('original_image_id', 'Unavailable')}\n"
                f"Source photo / bridge group: {group}\n\nThese labels are for comparison only."
            )
        source_url = self.fields["source_url"]
        current_url = source_url.get()
        value = simpledialog.askstring(
            "Source annotation",
            details + "\n\nSource URL (edit only to correct the manifest record)",
            initialvalue=current_url, parent=self.root,
        )
        if value is not None and value.strip() != current_url:
            source_url.set(value.strip())

    def save(self):
        edits = self.edits()
        try:
            if edits["verification_status"] == "verified" and self.image is None:
                raise ValueError("Load a valid image before marking it verified.")
            backup = self.manifest.save(self.index, edits, permission_confirmed=self.confirmed.get())
        except (OSError, ValueError) as exc:
            messagebox.showerror("Could not save annotation", str(exc), parent=self.root)
            return False
        self.initial = edits
        self.update_summary()
        self.status.set(f"Saved. Backup: {backup.name}" if backup else "No annotation changes to save.")
        return True

    def leave(self):
        if self.edits() == self.initial:
            return True
        choice = messagebox.askyesnocancel(
            "Unsaved annotation", "Save these edits before leaving this image?", parent=self.root
        )
        if choice is True:
            return self.save()
        return choice is False

    def move(self, offset):
        target = self.index + offset
        if 0 <= target < len(self.manifest.rows) and self.leave():
            self.show(target)

    def skip(self):
        if not self.leave():
            return
        target = self.manifest.next_unverified(self.index)
        if target is None:
            self.show(self.index)
            self.status.set("No other unverified image.")
        else:
            self.show(target)

    def close(self):
        if self.leave():
            self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/dataset/annotations.csv"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    args = parser.parse_args()
    try:
        manifest = ReviewManifest(args.manifest)
        if not manifest.rows:
            raise ValueError("Add at least one image to the manifest before opening the review tool.")
        data_root = args.data_root.resolve()
        provenance = load_provenance(data_root / "dataset" / "raw")
        root = tk.Tk()
    except (OSError, ValueError, KeyError, csv.Error, tk.TclError) as exc:
        print(f"Could not open annotation tool: {exc}", file=sys.stderr)
        return 1
    AnnotationWindow(root, manifest, data_root, provenance)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
