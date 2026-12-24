/** Every action is a command. The menus, the palette and the keyboard all use the same list. */

import { useEffect, useRef, useState } from "react";

export interface Command {
  menu: string;
  label: string;
  /** Such as "Ctrl K" or "Space". */
  keys?: string;
  enabled?: boolean;
  checked?: boolean;
  /** Draws a line above it in the menu. */
  apart?: boolean;
  run: () => void;
}

const NAMES: Record<string, string> = { " ": "Space", ArrowLeft: "Left", ArrowRight: "Right" };

export function useShortcuts(commands: Command[]) {
  const now = useRef(commands);
  now.current = commands;
  useEffect(() => {
    const press = (e: KeyboardEvent) => {
      const typing = (e.target as HTMLElement).closest("input:not([type=range]):not([type=checkbox]), dialog");
      if (typing && !e.ctrlKey) return;
      const name = NAMES[e.key] ?? (e.key.length === 1 ? e.key.toUpperCase() : e.key);
      const keys = (e.ctrlKey || e.metaKey ? "Ctrl " : "") + (e.shiftKey && name.length > 1 ? "Shift " : "") + name;
      const command = now.current.find((c) => c.keys === keys && c.enabled !== false);
      // Space on a button should press that button.
      if (!command || (name === "Space" && (e.target as HTMLElement).closest("button, [role=option]"))) return;
      e.preventDefault();
      command.run();
    };
    addEventListener("keydown", press);
    return () => removeEventListener("keydown", press);
  }, []);
}

export function Menus({ commands }: { commands: Command[] }) {
  const [open, setOpen] = useState<string | null>(null);
  const bar = useRef<HTMLElement>(null);
  const names = [...new Set(commands.map((c) => c.menu))];

  useEffect(() => {
    if (!open) return;
    bar.current?.querySelector<HTMLElement>("[role=menu] button:not(:disabled)")?.focus();
    const outside = (e: PointerEvent) => !bar.current?.contains(e.target as Node) && setOpen(null);
    addEventListener("pointerdown", outside);
    return () => removeEventListener("pointerdown", outside);
  }, [open]);

  const move = (e: React.KeyboardEvent) => {
    if (!open) return;
    const items = [...bar.current!.querySelectorAll<HTMLElement>("[role=menu] button:not(:disabled)")];
    const at = items.indexOf(document.activeElement as HTMLElement);
    const turn = (by: number) => setOpen(names.at((names.indexOf(open) + by) % names.length)!);
    if (e.key === "ArrowDown") items[(at + 1) % items.length]?.focus();
    else if (e.key === "ArrowUp") items.at(at - 1)?.focus();
    else if (e.key === "ArrowRight") turn(1);
    else if (e.key === "ArrowLeft") turn(-1);
    else if (e.key === "Escape") {
      bar.current!.querySelector<HTMLElement>("[aria-expanded=true]")?.focus();
      setOpen(null);
    } else return;
    e.preventDefault();
    e.stopPropagation();
  };

  return (
    <nav className="menus" ref={bar} onKeyDown={move} aria-label="Menus">
      {names.map((name) => (
        <div key={name}>
          <button
            aria-haspopup="menu"
            aria-expanded={open === name}
            onClick={() => setOpen(open === name ? null : name)}
            onPointerEnter={() => open && setOpen(name)}
          >
            {name}
          </button>
          {open === name && (
            <div role="menu" className="menu">
              {commands
                .filter((c) => c.menu === name)
                .map((c) => (
                  <button
                    key={c.label}
                    role={c.checked === undefined ? "menuitem" : "menuitemcheckbox"}
                    aria-checked={c.checked}
                    className={c.apart ? "apart" : ""}
                    disabled={c.enabled === false}
                    onClick={() => {
                      setOpen(null);
                      c.run();
                    }}
                  >
                    <span>
                      <i>{c.checked ? "✓" : ""}</i>
                      {c.label}
                    </span>
                    <kbd>{c.keys}</kbd>
                  </button>
                ))}
            </div>
          )}
        </div>
      ))}
    </nav>
  );
}

/** A window over the page. Escape and a click beside it close it. */
export function Dialog({ label, onClose, children }: { label: string; onClose: () => void; children: React.ReactNode }) {
  const element = useRef<HTMLDialogElement>(null);
  useEffect(() => element.current!.showModal(), []);
  return (
    <dialog
      ref={element}
      aria-label={label}
      onClose={onClose}
      onPointerDown={(e) => e.target === element.current && element.current.close()}
    >
      {children}
    </dialog>
  );
}

export function Palette({ commands, onClose }: { commands: Command[]; onClose: () => void }) {
  const [text, setText] = useState("");
  const [at, setAt] = useState(0);
  const words = text.toLowerCase().split(/\s+/);
  const name = (c: Command) => `${c.menu} ${c.label}`.toLowerCase();
  // Commands with a word that starts as typed come first: "2" means 2× before 0.25×.
  const starts = (c: Command) => words.filter((w) => name(c).split(" ").some((part) => part.startsWith(w))).length;
  const found = commands
    .filter((c) => c.enabled !== false && words.every((w) => name(c).includes(w)))
    .sort((a, b) => starts(b) - starts(a));
  const chosen = Math.min(at, found.length - 1);
  const start = (command?: Command) => {
    if (!command) return;
    onClose();
    command.run();
  };
  return (
    <Dialog label="Commands" onClose={onClose}>
      <input
        className="search"
        autoFocus
        placeholder="Type a command"
        role="combobox"
        aria-expanded
        aria-controls="found"
        aria-activedescendant={`found-${chosen}`}
        value={text}
        onChange={(e) => (setText(e.target.value), setAt(0))}
        onKeyDown={(e) => {
          if (e.key === "ArrowDown") setAt((chosen + 1) % found.length);
          else if (e.key === "ArrowUp") setAt((chosen + found.length - 1) % found.length);
          else if (e.key === "Enter") start(found[chosen]);
          else return;
          e.preventDefault();
        }}
      />
      <div id="found" role="listbox" className="found">
        {found.map((c, i) => (
          <div
            key={c.menu + c.label}
            id={`found-${i}`}
            role="option"
            aria-selected={i === chosen}
            className="row"
            ref={(element) => {
              if (i === chosen) element?.scrollIntoView({ block: "nearest" });
            }}
            onClick={() => start(c)}
          >
            <span>
              <small>{c.menu}</small> {c.label}
            </span>
            <kbd>{c.keys}</kbd>
          </div>
        ))}
        {!found.length && <p className="note">No command matches.</p>}
      </div>
    </Dialog>
  );
}
