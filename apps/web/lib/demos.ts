export type Demo = {
  id: number;
  label: string;
  sub: string;
  query: string;
  files: string[];
};

export const DEMOS: Demo[] = [
  {
    id: 1,
    label: "DEMO 1",
    sub: "Single",
    query: "Describe the land-cover and major objects visible in this image.",
    files: ["data/demo/single_image/scene_1.png"],
  },
  {
    id: 2,
    label: "DEMO 2",
    sub: "Temporal",
    query: "What changed between these two dates, and where did the change occur?",
    files: ["data/demo/temporal_pairs/flood_T1.png", "data/demo/temporal_pairs/flood_T2.png"],
  },
  {
    id: 3,
    label: "DEMO 3",
    sub: "Opt+SAR",
    query: "Use the optical and SAR images together to identify built-up and water-covered regions.",
    files: ["data/demo/optical_sar_pairs/pair1_optical.png", "data/demo/optical_sar_pairs/pair1_sar.png"],
  },
  {
    id: 4,
    label: "DEMO 4",
    sub: "Hero ★",
    query: "What changed between the two dates, and can the SAR imagery corroborate the change?",
    files: [
      "data/demo/temporal_pairs/flood_T1.png",
      "data/demo/temporal_pairs/flood_T2.png",
      "data/demo/optical_sar_pairs/flood_sar.png",
    ],
  },
  {
    id: 5,
    label: "DEMO 5",
    sub: "Invalid",
    query: "What changed between these two dates?",
    files: ["data/demo/invalid_inputs/small_128.png", "data/demo/invalid_inputs/large_512.png"],
  },
];

export function getDemo(id: number): Demo | undefined {
  return DEMOS.find((d) => d.id === id);
}

export async function loadDemoFiles(demo: Demo): Promise<File[]> {
  return Promise.all(
    demo.files.map(async (path) => {
      const r = await fetch("/" + path);
      if (!r.ok) throw new Error(`Failed to fetch ${path}: ${r.status}`);
      const contentType = r.headers.get("content-type") || "";
      if (contentType.includes("text/html")) throw new Error(`Got HTML for ${path} — API not reachable`);
      const blob = await r.blob();
      return new File([blob], path.split("/").pop()!, { type: blob.type || "image/png" });
    })
  );
}
