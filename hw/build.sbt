ThisBuild / scalaVersion := "2.13.15"
ThisBuild / organization := "org.aurora"
ThisBuild / version := "0.1.0"

lazy val chiselVersion = "6.7.0"

lazy val aurora = (project in file("."))
  .settings(
    name := "aurora-gpu",
    libraryDependencies ++= Seq(
      "org.chipsalliance" %% "chisel" % chiselVersion,
      "org.scalameta" %% "munit" % "1.0.2" % Test
    ),
    addCompilerPlugin("org.chipsalliance" % "chisel-plugin" % chiselVersion cross CrossVersion.full),
    scalacOptions ++= Seq(
      "-deprecation",
      "-feature",
      "-language:reflectiveCalls",
      "-Xcheckinit"
    ),
    Test / parallelExecution := false,
    Compile / run / fork := true,
    Compile / run / javaOptions ++= Seq("-Xmx6G", "-Xss16M")
  )
