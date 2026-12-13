/**
 * Thin Radix wrappers for V1.1 CAD chrome.
 * Presentation/a11y only — no clinical semantics.
 */

import * as Collapsible from "@radix-ui/react-collapsible";
import * as Dialog from "@radix-ui/react-dialog";
import * as DropdownMenu from "@radix-ui/react-dropdown-menu";
import * as Tooltip from "@radix-ui/react-tooltip";
import type { ReactNode } from "react";

export function CadTooltipProvider({ children }: { children: ReactNode }): JSX.Element {
  return (
    <Tooltip.Provider delayDuration={280} skipDelayDuration={120}>
      {children}
    </Tooltip.Provider>
  );
}

export function CadTooltip({
  content,
  children,
  side = "right",
}: {
  content: string;
  children: ReactNode;
  side?: "top" | "right" | "bottom" | "left";
}): JSX.Element {
  return (
    <Tooltip.Root>
      <Tooltip.Trigger asChild>{children}</Tooltip.Trigger>
      <Tooltip.Portal>
        <Tooltip.Content className="v11-tooltip" side={side} sideOffset={6}>
          {content}
          <Tooltip.Arrow className="v11-tooltip-arrow" />
        </Tooltip.Content>
      </Tooltip.Portal>
    </Tooltip.Root>
  );
}

export function CadCollapsible({
  open,
  onOpenChange,
  trigger,
  children,
  testId,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  trigger: ReactNode;
  children: ReactNode;
  testId?: string;
}): JSX.Element {
  return (
    <Collapsible.Root open={open} onOpenChange={onOpenChange} data-testid={testId}>
      <Collapsible.Trigger asChild>{trigger}</Collapsible.Trigger>
      <Collapsible.Content className="v11-collapsible-content">{children}</Collapsible.Content>
    </Collapsible.Root>
  );
}

export const CadDialog = Dialog;
export const CadDropdownMenu = DropdownMenu;
