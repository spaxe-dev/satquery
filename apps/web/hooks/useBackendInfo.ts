"use client";

import { useEffect, useState } from "react";
import { getHealth, getRegistry } from "@/lib/api";
import type { Health, Registry } from "@/lib/schemas";

export function useBackendInfo() {
  const [health, setHealth] = useState<Health | null>(null);
  const [registry, setRegistry] = useState<Registry | null>(null);

  useEffect(() => {
    getHealth().then(setHealth).catch(() => setHealth({ status: "offline" }));
    getRegistry().then(setRegistry).catch(() => {});
    const id = setInterval(() => getHealth().then(setHealth).catch(() => {}), 8000);
    return () => clearInterval(id);
  }, []);

  return { health, registry };
}
