import { describe, expect, it } from "vitest";

import { displayDealName } from "@/components/Masthead";

describe("displayDealName", () => {
  it("turns an id-like name into words", () => {
    expect(displayDealName("aurora_vertex_2024")).toBe("Aurora Vertex 2024");
  });

  it("keeps a name someone typed as written", () => {
    expect(displayDealName("Aurora / Vertex 2024")).toBe("Aurora / Vertex 2024");
    expect(displayDealName("acme")).toBe("acme");
    expect(displayDealName("Project_Falcon")).toBe("Project_Falcon");
  });
});
