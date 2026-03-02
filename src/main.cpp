#undef GLFW_DLL
#include <iostream>
#include <vector>
#include <cmath>

#include <GL/glew.h>
#include <GLFW/glfw3.h>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

#include "Libs/Window.h"
#include "Libs/Shader.h"

/*
Lab 1 (Advanced Computer Graphics) — Back to Basics: Polygons
Goals:
  1) Understand the minimal OpenGL draw pipeline (VAO/VBO/EBO).
  2) Draw: Triangle -> Quad -> N-gon (triangle fan indices).
  3) Practice shader loading + uniform usage (uMVP, uColor).

Controls:
  - ESC: close window
  - 1: draw triangle
  - 2: draw quad
  - 3: draw regular N-gon (default N=8)
  - UP/DOWN: increase/decrease N (clamped 3..64) when in N-gon mode
*/

static const GLint WIDTH = 900, HEIGHT = 650;

enum class Mode
{
    TRIANGLE = 1,
    QUAD = 2,
    NGON = 3
};

struct MeshGL
{
    GLuint VAO = 0, VBO = 0, EBO = 0;
    GLsizei indexCount = 0;

    void destroy()
    {
        if (EBO)
            glDeleteBuffers(1, &EBO);
        if (VBO)
            glDeleteBuffers(1, &VBO);
        if (VAO)
            glDeleteVertexArrays(1, &VAO);
        VAO = VBO = EBO = 0;
        indexCount = 0;
    }
};

struct LinesGL
{
    GLuint VAO = 0, VBO = 0;
    GLsizei vertexCount = 0;

    void destroy()
    {
        if (VBO)
            glDeleteBuffers(1, &VBO);
        if (VAO)
            glDeleteVertexArrays(1, &VAO);
        VAO = VBO = 0;
        vertexCount = 0;
    }
};

static MeshGL buildIndexedMesh(const std::vector<float> &positions, const std::vector<unsigned int> &indices)
{
    MeshGL m;
    glGenVertexArrays(1, &m.VAO);
    glBindVertexArray(m.VAO);

    glGenBuffers(1, &m.VBO);
    glBindBuffer(GL_ARRAY_BUFFER, m.VBO);
    glBufferData(GL_ARRAY_BUFFER, positions.size() * sizeof(float), positions.data(), GL_STATIC_DRAW);

    glGenBuffers(1, &m.EBO);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, m.EBO);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices.size() * sizeof(unsigned int), indices.data(), GL_STATIC_DRAW);

    const GLsizei stride = 8 * sizeof(float);
    // location 0: aPos (vec3)
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, stride, (void *)(0));
    glEnableVertexAttribArray(0);
    // location 1: aNormal (vec3)
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, stride, (void *)(3 * sizeof(float)));
    glEnableVertexAttribArray(1);
    // location 2: aUV (vec2)
    glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, stride, (void *)(6 * sizeof(float)));
    glEnableVertexAttribArray(2);

    // aPos (vec3)
    // glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 3 * sizeof(float), (void *)0);
    // glEnableVertexAttribArray(0);

    glBindVertexArray(0);

    m.indexCount = static_cast<GLsizei>(indices.size());
    return m;
}

static MeshGL makeTriangle()
{
    // CCW triangle in clip-ish space
    glm::vec3 n(0.0f, 0.0f, 1.0f);
    // per-vertex: pos(3), normal(3), uv(2)
    std::vector<float> v = {
        // pos // normal // uv
        -0.6f, -0.5f, 0.0f, n.x, n.y, n.z, 0.0f, 0.0f,
        0.6f, -0.5f, 0.0f, n.x, n.y, n.z, 1.0f, 0.0f,
        0.0f, 0.6f, 0.0f, n.x, n.y, n.z, 0.5f, 1.0f};
    std::vector<unsigned int> idx = {0, 1, 2};
    return buildIndexedMesh(v, idx);
}

static MeshGL makeQuad()
{
    glm::vec3 n(0.0f, 0.0f, 1.0f);
    std::vector<float> v = {
        // pos // normal // uv
        -0.6f, -0.5f, 0.0f, n.x, n.y, n.z, 0.0f, 0.0f, // 0
        0.6f, -0.5f, 0.0f, n.x, n.y, n.z, 1.0f, 0.0f,  // 1
        0.6f, 0.5f, 0.0f, n.x, n.y, n.z, 1.0f, 1.0f,   // 2
        -0.6f, 0.5f, 0.0f, n.x, n.y, n.z, 0.0f, 1.0f   // 3
    };
    std::vector<unsigned int> idx = {0, 1, 2, 0, 2, 3};
    return buildIndexedMesh(v, idx);
}

// Lab 2
static MeshGL makeSphere(int stacks = 32, int slices = 64)
{
    // Vertex layout: pos(3), normal(3), uv(2) = 8 floats
    std::vector<float> v;
    std::vector<unsigned int> idx;
    v.reserve((stacks + 1) * (slices + 1) * 8);
    const float PI = 3.14159265358979323846f;
    for (int i = 0; i <= stacks; ++i)
    {
        float t = float(i) / float(stacks); // [0,1]
        float phi = t * PI;                 // [0,PI]
        for (int j = 0; j <= slices; ++j)
        {
            float s = float(j) / float(slices); // [0,1]
            float theta = s * 2.0f * PI;        // [0,2PI]
            float x = std::sin(phi) * std::cos(theta);
            float y = std::cos(phi);
            float z = std::sin(phi) * std::sin(theta);
            // Position (unit sphere)
            glm::vec3 pos(x, y, z);
            // Normal (same as pos for unit sphere)
            glm::vec3 n = glm::normalize(pos);
            // UV
            glm::vec2 uv(s, 1.0f - t);
            // pack vertex
            v.push_back(pos.x);
            v.push_back(pos.y);
            v.push_back(pos.z);
            v.push_back(n.x);
            v.push_back(n.y);
            v.push_back(n.z);
            v.push_back(uv.x);
            v.push_back(uv.y);
        }
    }
    // Indices (two triangles per quad)
    const int ring = slices + 1;
    for (int i = 0; i < stacks; ++i)
    {
        for (int j = 0; j < slices; ++j)
        {
            int a = i * ring + j;
            int b = (i + 1) * ring + j;
            int c = (i + 1) * ring + (j + 1);
            int d = i * ring + (j + 1);
            idx.push_back(a);
            idx.push_back(b);
            idx.push_back(c);
            idx.push_back(a);
            idx.push_back(c);
            idx.push_back(d);
        }
    }
    return buildIndexedMesh(v, idx);
}

static MeshGL makeNGon(int N)
{
    // Regular N-gon centered at origin, radius r.
    // We triangulate using a triangle fan from the center vertex.
    const float r = 0.65f;
    const float PI = 3.14159265358979323846f;
    glm::vec3 n(0.0f, 0.0f, 1.0f);
    // positions: [center] + N ring vertices
    std::vector<float> v;
    v.reserve((N + 1) * 3);

    // center
    // vertices: center + N ring vertices, each is 8 floats
    auto pushVertex = [&](float x, float y, float z, const glm::vec3 &normal, float u, float vv)
    {
        v.push_back(x);
        v.push_back(y);
        v.push_back(z);
        v.push_back(normal.x);
        v.push_back(normal.y);
        v.push_back(normal.z);
        v.push_back(u);
        v.push_back(vv);
    };
    // Center vertex: UV at center
    pushVertex(0.0f, 0.0f, 0.0f, n, 0.5f, 0.5f);
    // Ring vertices: UV from normalized x,y ([-r,r] -> [0,1])
    for (int i = 0; i < N; i++)
    {
        float a = (2.0f * PI * i) / N;
        float x = r * std::cos(a);
        float y = r * std::sin(a);
        float u = (x / r) * 0.5f + 0.5f;
        float vv = (y / r) * 0.5f + 0.5f;
        pushVertex(x, y, 0.0f, n, u, vv);
    }
    // indices for fan: (0, i, i+1) for i=1..N-1 and wrap
    std::vector<unsigned int> idx;
    idx.reserve(N * 3);
    for (int i = 1; i <= N; i++)
    {
        unsigned int a = 0;
        unsigned int b = i;
        unsigned int c = (i % N) + 1; // wrap to 1
        idx.push_back(a);
        idx.push_back(b);
        idx.push_back(c);
    }

    return buildIndexedMesh(v, idx);
}

static void setWindowTitle(GLFWwindow *w, Mode mode, int N)
{
    std::string title = "Lab 1 - Polygons | Mode: ";
    if (mode == Mode::TRIANGLE)
        title += "Triangle";
    else if (mode == Mode::QUAD)
        title += "Quad";
    else
        title += "N-gon (N=" + std::to_string(N) + ")";
    glfwSetWindowTitle(w, title.c_str());
}
// LAB 2 main
// int main()
// {
//     Window mainWindow(WIDTH, HEIGHT, 3, 3);
//     if (mainWindow.initialise() != 0)
//     {
//         std::cerr << "Failed to initialize window.\n";
//         return 1;
//     }
//     GLFWwindow *w = mainWindow.getWindow();
//     glfwSetWindowTitle(w, "Lab 2 - Physically Based Rendering (PBR)");
//     glEnable(GL_DEPTH_TEST);
//     glDepthFunc(GL_LESS);
//     // PBR shader
//     Shader pbr;
//     pbr.CreateFromFiles("Shaders/Lab2/pbr.vert", "Shaders/Lab2/pbr.frag");
//     GLuint uModel = pbr.GetUniformLocation("uModel");
//     GLuint uView = pbr.GetUniformLocation("uView");
//     GLuint uProj = pbr.GetUniformLocation("uProj");
//     GLuint uCamPos = pbr.GetUniformLocation("uCamPos");
//     GLuint uAlbedo = pbr.GetUniformLocation("uAlbedo");
//     GLuint uMetallic = pbr.GetUniformLocation("uMetallic");
//     GLuint uRoughness = pbr.GetUniformLocation("uRoughness");
//     GLuint uAO = pbr.GetUniformLocation("uAO");
//     auto srgbToLinear = [](glm::vec3 c)
//     {
//         return glm::vec3(std::pow(c.x, 2.2f), std::pow(c.y, 2.2f), std::pow(c.z, 2.2f));
//     };
//     GLuint uLightCount = pbr.GetUniformLocation("uLightCount");
//     // arrays: "uLightPos[0]" etc
//     GLuint uLightPos0 = pbr.GetUniformLocation("uLightPos[0]");
//     GLuint uLightCol0 = pbr.GetUniformLocation("uLightColor[0]");
//     // Build meshes
//     MeshGL sphere = makeSphere(32, 64);
//     glm::vec3 camPos(0.0f, 0.0f, 13.5f);
//     glm::mat4 view = glm::lookAt(camPos, glm::vec3(0, 0, 0), glm::vec3(0, 1, 0));
//     glm::mat4 proj = glm::perspective(glm::radians(45.0f),
//                                       float(WIDTH) / float(HEIGHT),
//                                       0.1f, 100.0f);
//     glClearColor(0.08f, 0.08f, 0.10f, 1.0f);
//     float metallic = 0.0f;
//     float roughness = 0.35f;
//     glm::vec3 albedo(0.95f, 0.0f, 0.0f);
//     float ao = 1.0f;
//     // Helper clamp
//     auto clampf = [](float x, float lo, float hi)
//     { return std::max(lo, std::min(hi, x)); };
//     while (!glfwWindowShouldClose(w))
//     {
//         glfwPollEvents();
//         // --- One-press-per-action input (avoids fast auto-repeat when key is held)
//         static int prev[GLFW_KEY_LAST + 1] = {0};
//         auto pressedOnce = [&](int key) -> bool
//         {
//             int cur = glfwGetKey(w, key);
//             bool fired = (cur == GLFW_PRESS && prev[key] != GLFW_PRESS);
//             prev[key] = cur;
//             return fired;
//         };
//         if (pressedOnce(GLFW_KEY_ESCAPE))
//             glfwSetWindowShouldClose(w, GLFW_TRUE);
//         const float step = 0.05f;
//         // cycle albedo presets to see material response better
//         if (pressedOnce(GLFW_KEY_C))
//         {
//             static int preset = 0;
//             preset = (preset + 1) % 4;
//             if (preset == 0)
//                 albedo = glm::vec3(0.95f, 0.00f, 0.00f); // red
//             if (preset == 1)
//                 albedo = glm::vec3(0.00f, 0.65f, 1.00f); // blue-ish
//             if (preset == 2)
//                 albedo = glm::vec3(0.95f, 0.85f, 0.30f); // gold-ish base
//             if (preset == 3)
//                 albedo = glm::vec3(0.90f, 0.90f, 0.90f); // neutral
//         }
//         glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
//         pbr.UseShader();
//         glUniformMatrix4fv(uView, 1, GL_FALSE, &view[0][0]);
//         glUniformMatrix4fv(uProj, 1, GL_FALSE, &proj[0][0]);
//         glUniform3f(uCamPos, camPos.x, camPos.y, camPos.z);
//         float t = static_cast<float>(glfwGetTime());
//         // Circular motion around the grid
//         glm::vec3 lightPos0(6.0f * std::cos(t * 0.7f), 4.0f, 6.0f * std::sin(t * 0.7f));
//         glm::vec3 lightPos1(6.0f * std::cos(t * 0.7f + 3.14159f), 4.0f, 6.0f * std::sin(t * 0.7f + 3.14159f));
//         glm::vec3 lightPos2(0.0f, 6.0f + 1.5f * std::sin(t * 1.3f), 0.0f);
//         glm::vec3 lightPos3(8.0f * std::cos(t * 0.35f), -2.5f, 8.0f * std::sin(t * 0.35f));
//         // Intensities (HDR-ish)
//         glm::vec3 lightCol0(80.0f, 80.0f, 80.0f);
//         glm::vec3 lightCol1(50.0f, 50.0f, 50.0f);
//         glm::vec3 lightCol2(30.0f, 30.0f, 30.0f);
//         glm::vec3 lightCol3(10.0f, 10.0f, 10.0f);
//         glUniform1i(uLightCount, 4);
//         glUniform3fv(pbr.GetUniformLocation("uLightPos[0]"), 1, &lightPos0[0]);
//         glUniform3fv(pbr.GetUniformLocation("uLightPos[1]"), 1, &lightPos1[0]);
//         glUniform3fv(pbr.GetUniformLocation("uLightPos[2]"), 1, &lightPos2[0]);
//         glUniform3fv(pbr.GetUniformLocation("uLightPos[3]"), 1, &lightPos3[0]);
//         // Upload colors
//         glUniform3fv(pbr.GetUniformLocation("uLightColor[0]"), 1, &lightCol0[0]);
//         glUniform3fv(pbr.GetUniformLocation("uLightColor[1]"), 1, &lightCol1[0]);
//         glUniform3fv(pbr.GetUniformLocation("uLightColor[2]"), 1, &lightCol2[0]);
//         glUniform3fv(pbr.GetUniformLocation("uLightColor[3]"), 1, &lightCol3[0]);
//         // ---- Material constants
//         glm::vec3 albedoSRGB = albedo;
//         glm::vec3 albedoLin = srgbToLinear(albedoSRGB);
//         glUniform3f(uAlbedo, albedoLin.x, albedoLin.y, albedoLin.z);
//         glUniform1f(uAO, ao);
//         // ---- Grid parameters
//         const int rows = 5;         // metallic
//         const int cols = 5;         // roughness
//         const float spacing = 2.2f; // distance between spheres
//         const float startX = -0.5f * (cols - 1) * spacing;
//         const float startY = -0.5f * (rows - 1) * spacing;
//         // Draw spheres
//         glBindVertexArray(sphere.VAO);
//         for (int r = 0; r < rows; r++)
//         {
//             // metallic from 0 -> 1 across rows
//             float m = float(r) / float(rows - 1); // 0..1
//             glUniform1f(uMetallic, m);
//             for (int c = 0; c < cols; c++)
//             {
//                 // roughness from 0.05 -> 1 across columns
//                 float t = float(c) / float(cols - 1);     // 0..1
//                 float rough = 0.05f + t * (1.0f - 0.05f); // 0.05..1
//                 glUniform1f(uRoughness, rough);
//                 float x = startX + c * spacing;
//                 float y = startY + (rows - 1 - r) * spacing; // top row = r=0
//                 glm::mat4 model(1.0f);
//                 model = glm::translate(model, glm::vec3(x, y, 0.0f));
//                 model = glm::scale(model, glm::vec3(1.0f)); // optional
//                 glUniformMatrix4fv(uModel, 1, GL_FALSE, &model[0][0]);
//                 glDrawElements(GL_TRIANGLES, sphere.indexCount, GL_UNSIGNED_INT, 0);
//             }
//         }
//         glBindVertexArray(0);
//         glUseProgram(0);
//         glfwSwapBuffers(w);
//     }
//     sphere.destroy();
//     return 0;
// }

struct Node
{
    int parent = -1;
    glm::mat4 localFrame = glm::mat4(1.0f);
    glm::mat4 worldFrame = glm::mat4(1.0f);
    glm::mat4 drawFromFrame = glm::mat4(1.0f);
    glm::vec3 color = glm::vec3(1.0f);
};

static void updateWorldFrames(std::vector<Node> &nodes)
{
    for (size_t i = 0; i < nodes.size(); i++)
    {
        if (nodes[i].parent < 0)
        {
            nodes[i].worldFrame = nodes[i].localFrame;
        }
        else
        {
            nodes[i].worldFrame =
                nodes[nodes[i].parent].worldFrame *
                nodes[i].localFrame;
        }
    }
}

static LinesGL makeAxes(float s = 0.7f)
{
    float data[] = {
        0, 0, 0, 1, 0, 0, s, 0, 0, 1, 0, 0,
        0, 0, 0, 0, 1, 0, 0, s, 0, 0, 1, 0,
        0, 0, 0, 0, 0, 1, 0, 0, s, 0, 0, 1};

    LinesGL l;
    glGenVertexArrays(1, &l.VAO);
    glBindVertexArray(l.VAO);

    glGenBuffers(1, &l.VBO);
    glBindBuffer(GL_ARRAY_BUFFER, l.VBO);
    glBufferData(GL_ARRAY_BUFFER, sizeof(data), data, GL_STATIC_DRAW);

    // pos (vec3) at location 0
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 6 * sizeof(float), (void *)0);
    glEnableVertexAttribArray(0);
    // color (vec3) at location 1
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 6 * sizeof(float), (void *)(3 * sizeof(float)));
    glEnableVertexAttribArray(1);

    glBindVertexArray(0);
    l.vertexCount = 6; // 3 lines x 2 vertices
    return l;
}

static MeshGL makeBox(float w = 0.5f, float h = 1.0f, float d = 0.5f)
{
    float x = w * 0.5f, y = h * 0.5f, z = d * 0.5f;

    // Each row: px,py,pz, nx,ny,nz, u,v
    std::vector<float> v = {
        // Front face (normal 0,0,1)
        -x,
        -y,
        z,
        0,
        0,
        1,
        0,
        0,
        x,
        -y,
        z,
        0,
        0,
        1,
        1,
        0,
        x,
        y,
        z,
        0,
        0,
        1,
        1,
        1,
        -x,
        y,
        z,
        0,
        0,
        1,
        0,
        1,
        // Back face (normal 0,0,-1)
        x,
        -y,
        -z,
        0,
        0,
        -1,
        0,
        0,
        -x,
        -y,
        -z,
        0,
        0,
        -1,
        1,
        0,
        -x,
        y,
        -z,
        0,
        0,
        -1,
        1,
        1,
        x,
        y,
        -z,
        0,
        0,
        -1,
        0,
        1,
        // Left face (normal -1,0,0)
        -x,
        -y,
        -z,
        -1,
        0,
        0,
        0,
        0,
        -x,
        -y,
        z,
        -1,
        0,
        0,
        1,
        0,
        -x,
        y,
        z,
        -1,
        0,
        0,
        1,
        1,
        -x,
        y,
        -z,
        -1,
        0,
        0,
        0,
        1,
        // Right face (normal 1,0,0)
        x,
        -y,
        z,
        1,
        0,
        0,
        0,
        0,
        x,
        -y,
        -z,
        1,
        0,
        0,
        1,
        0,
        x,
        y,
        -z,
        1,
        0,
        0,
        1,
        1,
        x,
        y,
        z,
        1,
        0,
        0,
        0,
        1,
        // Top face (normal 0,1,0)
        -x,
        y,
        z,
        0,
        1,
        0,
        0,
        0,
        x,
        y,
        z,
        0,
        1,
        0,
        1,
        0,
        x,
        y,
        -z,
        0,
        1,
        0,
        1,
        1,
        -x,
        y,
        -z,
        0,
        1,
        0,
        0,
        1,
        // Bottom face (normal 0,-1,0)
        -x,
        -y,
        -z,
        0,
        -1,
        0,
        0,
        0,
        x,
        -y,
        -z,
        0,
        -1,
        0,
        1,
        0,
        x,
        -y,
        z,
        0,
        -1,
        0,
        1,
        1,
        -x,
        -y,
        z,
        0,
        -1,
        0,
        0,
        1,
    };

    // Each face = 2 triangles = 6 indices, offset by face * 4
    std::vector<unsigned int> idx;
    for (int f = 0; f < 6; f++)
    {
        unsigned int base = f * 4;
        idx.push_back(base + 0);
        idx.push_back(base + 1);
        idx.push_back(base + 2);
        idx.push_back(base + 0);
        idx.push_back(base + 2);
        idx.push_back(base + 3);
    }

    return buildIndexedMesh(v, idx);
}

// LAB 1 main
//  int main()
//  {
//      Window mainWindow(WIDTH, HEIGHT, 3, 3);
//      if (mainWindow.initialise() != 0)
//      {
//          std::cerr << "Failed to initialize window.\n";
//          return 1;
//      }

//     // Basic shader (solid color + MVP)
//     Shader shader;
//     shader.CreateFromFiles("Shaders/Lab1/basic.vert", "Shaders/Lab1/basic.frag");

//     GLuint uMVP = shader.GetUniformLocation("uMVP");
//     GLuint uColor = shader.GetUniformLocation("uColor");

//     // Build initial meshes
//     MeshGL tri = makeTriangle();
//     MeshGL quad = makeQuad();

//     int N = 8;
//     MeshGL ngon = makeNGon(N);

//     Mode mode = Mode::TRIANGLE;
//     GLFWwindow *w = mainWindow.getWindow();
//     setWindowTitle(w, mode, N);

//     // Simple camera-like transform (just MVP for 2D-ish viewing)
//     glm::mat4 proj = glm::ortho(-1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f);
//     glm::mat4 view = glm::mat4(1.0f);

//     glClearColor(0.08f, 0.08f, 0.10f, 1.0f);

//     int debugMode = 0;

//     while (!glfwWindowShouldClose(w))
//     {
//         glfwPollEvents();
//         // --- One-press-per-action input (avoids fast auto-repeat when key is held)
//         static int prev[GLFW_KEY_LAST + 1] = {0};
//         auto pressedOnce = [&](int key) -> bool
//         {
//             int cur = glfwGetKey(w, key);
//             bool fired = (cur == GLFW_PRESS && prev[key] != GLFW_PRESS);
//             prev[key] = cur;
//             return fired;
//         };

//         if (pressedOnce(GLFW_KEY_ESCAPE))
//             glfwSetWindowShouldClose(w, GLFW_TRUE);

//         // Mode switches (one press)
//         if (pressedOnce(GLFW_KEY_1))
//         {
//             mode = Mode::TRIANGLE;
//             setWindowTitle(w, mode, N);
//         }
//         if (pressedOnce(GLFW_KEY_2))
//         {
//             mode = Mode::QUAD;
//             setWindowTitle(w, mode, N);
//         }
//         if (pressedOnce(GLFW_KEY_3))
//         {
//             mode = Mode::NGON;
//             setWindowTitle(w, mode, N);
//         }

//         if (pressedOnce(GLFW_KEY_F1))
//             debugMode = 0; // normal
//         if (pressedOnce(GLFW_KEY_F2))
//             debugMode = 1; // vertex-id
//         if (pressedOnce(GLFW_KEY_F3))
//             debugMode = 2; // position-as-color
//         if (pressedOnce(GLFW_KEY_F4))
//             debugMode = 3; // UV-as-color
//         if (pressedOnce(GLFW_KEY_F5))
//             debugMode = 4; // UV checker
//         // Adjust N only in NGON mode (simple key polling; good enough for lab)
//         if (mode == Mode::NGON)
//         {
//             bool rebuild = false;
//             if (pressedOnce(GLFW_KEY_UP))
//             {
//                 N = std::min(64, N + 1);
//                 rebuild = true;
//             }
//             if (pressedOnce(GLFW_KEY_DOWN))
//             {
//                 N = std::max(3, N - 1);
//                 rebuild = true;
//             }
//             if (rebuild)
//             {
//                 ngon.destroy();
//                 ngon = makeNGon(N);
//                 setWindowTitle(w, mode, N);
//             }
//         }

//         glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

//         shader.UseShader();

//         // A tiny rotation just to show MVP is working
//         float t = static_cast<float>(glfwGetTime());
//         glm::mat4 model = glm::rotate(glm::mat4(1.0f), 0.15f * t, glm::vec3(0, 0, 1));
//         glm::mat4 mvp = proj * view * model;
//         glUniformMatrix4fv(uMVP, 1, GL_FALSE, &mvp[0][0]);

//         // Choose color by mode
//         glm::vec3 color(0.2f, 0.9f, 0.7f);
//         if (mode == Mode::TRIANGLE)
//             color = glm::vec3(0.95f, 0.55f, 0.20f);
//         if (mode == Mode::QUAD)
//             color = glm::vec3(0.35f, 0.70f, 1.00f);
//         if (mode == Mode::NGON)
//             color = glm::vec3(0.75f, 0.85f, 0.30f);
//         glUniform3f(uColor, color.x, color.y, color.z);

//         // Draw
//         const MeshGL *drawMesh = &tri;
//         if (mode == Mode::QUAD)
//             drawMesh = &quad;
//         if (mode == Mode::NGON)
//             drawMesh = &ngon;

//         glBindVertexArray(drawMesh->VAO);
//         glDrawElements(GL_TRIANGLES, drawMesh->indexCount, GL_UNSIGNED_INT, 0);
//         glBindVertexArray(0);
//         glUniform1i(uDebugMode, debugMode);

//         glUseProgram(0);

//         glfwSwapBuffers(w);
//     }

//     tri.destroy();
//     quad.destroy();
//     ngon.destroy();

//     return 0;
// }

// LAB 3 main
int main()
{
    Window mainWindow(WIDTH, HEIGHT, 3, 3);
    if (mainWindow.initialise() != 0)
    {
        std::cerr << "Failed to initialize window.\n";
        return 1;
    }
    GLFWwindow *w = mainWindow.getWindow();
    glfwSetWindowTitle(w, "Lab 3 - Forward Kinematics");
    glEnable(GL_DEPTH_TEST);
    Shader meshSh;
    meshSh.CreateFromFiles("Shaders/Lab3/mesh.vert", "Shaders/Lab3/mesh.frag");

    Shader lineSh;
    lineSh.CreateFromFiles("Shaders/Lab3/line.vert", "Shaders/Lab3/line.frag");
    GLuint uModel_m = meshSh.GetUniformLocation("uModel");
    GLuint uView_m = meshSh.GetUniformLocation("uView");
    GLuint uProj_m = meshSh.GetUniformLocation("uProj");
    GLuint uColor_m = meshSh.GetUniformLocation("uColor");
    GLuint uLightDir = meshSh.GetUniformLocation("uLightDir");

    GLuint uModel_l = lineSh.GetUniformLocation("uModel");
    GLuint uView_l = lineSh.GetUniformLocation("uView");
    GLuint uProj_l = lineSh.GetUniformLocation("uProj");

    meshSh.UseShader();
    glm::vec3 camPos(0.0f, 0.0f, 13.5f);
    glm::mat4 view = glm::lookAt(camPos, glm::vec3(0, 0, 0), glm::vec3(0, 1, 0));
    glm::mat4 proj = glm::perspective(glm::radians(45.0f),
                                      float(WIDTH) / float(HEIGHT),
                                      0.1f, 100.0f);
    glm::vec3 lightDir = glm::normalize(glm::vec3(1.0f, 1.0f, 1.0f));
    glm::mat4 model = glm::mat4(1.0f);
    glm::vec3 color(1.0f, 1.0f, 1.0f);
    // Create meshes we actually want
    MeshGL cube = makeBox(0.5f, 1.0f, 0.5f);
    LinesGL axes = makeAxes();
    glBindVertexArray(cube.VAO); // before the for loop

    float shoulderYaw = 0.0f;
    float shoulderPitch = 0.0f;
    float elbowBend = glm::radians(40.0f);
    float wristTwist = 0.0f;
    float fingerBend = glm::radians(20.0f);
    std::vector<Node> nodes(5); // Create nodes vector with 4 nodes
    nodes[0].parent = -1;
    nodes[1].parent = 0;
    nodes[2].parent = 1;
    nodes[3].parent = 2;
    nodes[4].parent = 3;

    nodes[1].drawFromFrame = glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, 0.5f, 0.0f));
    nodes[2].drawFromFrame = glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, 0.45f, 0.0f));
    nodes[3].drawFromFrame = glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, 0.35f, 0.0f));
    nodes[4].drawFromFrame = glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, 0.25f, 0.0f));

    auto rebuildFK = [&]()
    {
        float upperLen = 1.40f;
        float foreLen = 0.70f;
        float fingerLen = 0.30f;
        // Base
        nodes[1].drawFromFrame =
            glm::translate(glm::mat4(1.0f), glm::vec3(0, 0.5f, 0)) *
            glm::scale(glm::mat4(1.0f), glm::vec3(1.0f, 1.4f, 1.0f)); // taller

        // thinner
        nodes[2].drawFromFrame =
            glm::translate(glm::mat4(1.0f), glm::vec3(0, 0.35f, 0)) *
            glm::scale(glm::mat4(1.0f), glm::vec3(0.7f, 0.7f, 0.7f)); // smaller

        // fflat and wide
        nodes[3].drawFromFrame =
            glm::translate(glm::mat4(1.0f), glm::vec3(0, 0.2f, 0)) *
            glm::scale(glm::mat4(1.0f), glm::vec3(1.3f, 0.4f, 0.8f));

        nodes[0].localFrame = glm::mat4(1.0f);
        nodes[1].localFrame =
            glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, 0.24f, 0.0f)) *
            glm::rotate(glm::mat4(1.0f), shoulderYaw, glm::vec3(0, 1, 0)) *
            glm::rotate(glm::mat4(1.0f), shoulderPitch, glm::vec3(1, 0, 0));
        nodes[2].localFrame =
            glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, upperLen, 0.0f)) *
            glm::rotate(glm::mat4(1.0f), elbowBend, glm::vec3(1, 0, 0));
        nodes[3].localFrame =
            glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, foreLen, 0.0f)) *
            glm::rotate(glm::mat4(1.0f), wristTwist, glm::vec3(0, 1, 0));
        nodes[4].localFrame =
            glm::translate(glm::mat4(1.0f), glm::vec3(0, fingerLen, 0)) *
            glm::rotate(glm::mat4(1.0f), fingerBend, glm::vec3(1, 0, 0));
        updateWorldFrames(nodes);
    };

    rebuildFK();

    float lastTime = (float)glfwGetTime();

    while (!glfwWindowShouldClose(w))
    {
        float now = (float)glfwGetTime();
        float dt = now - lastTime;
        lastTime = now;
        float speed = 1.5f;

        glfwPollEvents();

        if (glfwGetKey(w, GLFW_KEY_Q) == GLFW_PRESS)
        {
            shoulderYaw += speed * dt;
            shoulderYaw = glm::clamp(shoulderYaw, glm::radians(-180.0f), glm::radians(180.0f));
            rebuildFK();
        }
        if (glfwGetKey(w, GLFW_KEY_E) == GLFW_PRESS)
        {
            shoulderYaw -= speed * dt;
            shoulderYaw = glm::clamp(shoulderYaw, glm::radians(-180.0f), glm::radians(180.0f));
            rebuildFK();
        }
        if (glfwGetKey(w, GLFW_KEY_W) == GLFW_PRESS)
        {
            shoulderPitch += speed * dt;
            shoulderPitch = glm::clamp(shoulderPitch, glm::radians(-90.0f), glm::radians(90.0f));
            rebuildFK();
        }
        if (glfwGetKey(w, GLFW_KEY_S) == GLFW_PRESS)
        {
            shoulderPitch -= speed * dt;
            shoulderPitch = glm::clamp(shoulderPitch, glm::radians(-90.0f), glm::radians(90.0f));
            rebuildFK();
        }
        if (glfwGetKey(w, GLFW_KEY_R) == GLFW_PRESS)
        {
            elbowBend += speed * dt;
            elbowBend = glm::clamp(elbowBend, glm::radians(0.0f), glm::radians(150.0f));
            rebuildFK();
        }
        if (glfwGetKey(w, GLFW_KEY_F) == GLFW_PRESS)
        {
            elbowBend -= speed * dt;
            elbowBend = glm::clamp(elbowBend, glm::radians(0.0f), glm::radians(150.0f));
            rebuildFK();
        }
        if (glfwGetKey(w, GLFW_KEY_T) == GLFW_PRESS)
        {
            wristTwist += speed * dt;
            wristTwist = glm::clamp(wristTwist, glm::radians(-90.0f), glm::radians(90.0f));
            rebuildFK();
        }
        if (glfwGetKey(w, GLFW_KEY_G) == GLFW_PRESS)
        {
            wristTwist -= speed * dt;
            wristTwist = glm::clamp(wristTwist, glm::radians(-90.0f), glm::radians(90.0f));
            rebuildFK();
        }
        if (glfwGetKey(w, GLFW_KEY_Y) == GLFW_PRESS)
        {
            fingerBend += speed * dt;
            fingerBend = glm::clamp(fingerBend, glm::radians(0.0f), glm::radians(90.0f));
            rebuildFK();
        }
        if (glfwGetKey(w, GLFW_KEY_H) == GLFW_PRESS)
        {
            fingerBend -= speed * dt;
            fingerBend = glm::clamp(fingerBend, glm::radians(0.0f), glm::radians(90.0f));
            rebuildFK();
        }

        glClearColor(0.1f, 0.1f, 0.1f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        // drawing goes here
        // draw cube
        meshSh.UseShader();
        glUniformMatrix4fv(uView_m, 1, GL_FALSE, glm::value_ptr(view));
        glUniformMatrix4fv(uProj_m, 1, GL_FALSE, glm::value_ptr(proj));
        glUniform3f(uLightDir, lightDir.x, lightDir.y, lightDir.z);
        // for each object
        glBindVertexArray(cube.VAO); // before the for loop
        for (auto &n : nodes)
        {
            glm::mat4 model = n.worldFrame * n.drawFromFrame;
            glUniformMatrix4fv(uModel_m, 1, GL_FALSE, &model[0][0]);
            glUniform3f(uColor_m, n.color.x, n.color.y, n.color.z);
            glDrawElements(GL_TRIANGLES, cube.indexCount, GL_UNSIGNED_INT, 0);
        }
        glBindVertexArray(0);

        // drawaxes
        lineSh.UseShader();
        glUniformMatrix4fv(uView_l, 1, GL_FALSE, glm::value_ptr(view));
        glUniformMatrix4fv(uProj_l, 1, GL_FALSE, glm::value_ptr(proj));

        glBindVertexArray(axes.VAO);
        for (auto &n : nodes)
        {
            glUniformMatrix4fv(uModel_l, 1, GL_FALSE, &n.worldFrame[0][0]);
            glDrawArrays(GL_LINES, 0, axes.vertexCount);
        }
        glBindVertexArray(0);
        glfwSwapBuffers(w);
    }
    cube.destroy();
    axes.destroy();
    return 0;
}